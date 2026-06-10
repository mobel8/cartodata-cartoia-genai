"""Lexique de ~200 skills data/IA + extraction déterministe par regex → table skills.

Conventions de matching (anti faux positifs, cf. mission) :
- mode 'ci'     : insensible à la casse, frontières de mots strictes ``(?<!\\w)…(?!\\w)`` ;
- mode 'cs'     : casse exacte — pour les marques qui sont aussi des mots courants
  (Excel, Spark, Tableau, React, Swift, Glue, Lambda, Parquet, Soda, …) ;
- mode 'strict' : casse exacte ET délimiteurs stricts — rejette ``& + # . / -`` adjacents.
  Réservé aux sigles courts ambigus (R, C, Go, SAS, DAX, RAG, SAFe) :
  'R&D' ne donne pas R, 'Gouvernance' ne donne pas Go, 'sas' minuscule ne donne pas SAS.
'AI' / 'IA' ne sont volontairement PAS des skills (trop ambigus).

Anti-hallucination : evidence = fenêtre de ±40 caractères du texte composé
(title + ' ' + snippet) autour du match exact ; le span matché est toujours un
substring exact de ce texte (vérifié par test).

raw_text est VOLONTAIREMENT EXCLU de l'extraction : c'est un chunk de page LISTE
WTTJ qui contient les cartes des offres VOISINES (vérifié sur données réelles :
« Mistral Ai — Modèles d'IA ouverts » est la carte employeur d'une offre adjacente,
comptée à tort comme compétence Mistral sur 60 offres). Attribution offre→skill
fiable = uniquement le texte propre à l'offre (titre + snippet). raw_text reste
utilisé par le RAG (rappel), où ce bruit est tolérable et documenté.

Limites documentées (choix conservateur, précision > rappel) :
- 'SAS' majuscule peut matcher la forme juridique française (« X SAS ») ;
- 'R' n'est pas reconnu collé à un slash (« Python/R ») ni suivi d'un point ;
- un sigle strict en toute fin de texte est rejeté (textes tronqués mi-mot) ;
- les offres WTTJ n'ont pas de snippet : leurs skills viennent du titre seul
  (rappel faible côté WTTJ, assumé et affiché dans l'UI).

Exécution : python -m cartoia.enrich.skills_lexicon
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from cartoia.config import DB_PATH
from cartoia.db import get_conn

logger = logging.getLogger(__name__)

EVIDENCE_WINDOW = 40  # caractères de contexte de part et d'autre du match

# Frontières par défaut : pas de caractère de mot collé (gère C++, .NET, CI/CD…).
# NB : l'apostrophe reste un délimiteur valide en mode ci/cs (« l'API », « d'Excel »).
_DEFAULT_B, _DEFAULT_E = r"(?<!\w)", r"(?!\w)"
# Frontières strictes (sigles ambigus) : rejette aussi & + # . / - et les apostrophes
# adjacentes (« C'est », « C’est » ≠ langage C) ; ';' collé avant rejeté (entités HTML
# « A&amp;C ») ; un sigle en toute fin de texte est rejeté (artefact de troncature des
# chunks raw_text, vérifié sur les données : « …Tech C » coupé de « Conseil »).
# '…' (U+2026) adjacent = phrase tronquée (« C… » ≠ langage C), rejeté aussi.
_STRICT_B = r"(?<![\w&+#./;'’…-])"
_STRICT_E = r"(?![\w&+#./'’…-])(?!\s*\Z)"

# canonical → [(pattern, mode)] ; mode ∈ {'ci', 'cs', 'strict'}.
LEXICON: dict[str, list[tuple[str, str]]] = {
    # --- Langages -------------------------------------------------------------
    "Python": [("python", "ci")],
    "SQL": [("sql", "ci")],
    "R": [("R", "strict")],
    "Java": [("java", "ci")],
    "Scala": [("scala", "ci")],
    "C": [("C", "strict")],
    "C++": [(r"c\+\+", "ci")],
    "C#": [(r"c#|csharp", "ci")],
    ".NET": [(r"\.net|dotnet", "ci")],
    "JavaScript": [("javascript", "ci")],
    "TypeScript": [("typescript", "ci")],
    # 'Go to Market' / 'Go Live' = expressions business, pas le langage Go.
    "Go": [(r"Go(?! ?[Ll]ive\b)(?! [Tt]o[- ][Mm]arket)", "strict"), ("golang", "ci")],
    "Rust": [("Rust", "cs")],
    "Kotlin": [("kotlin", "ci")],
    "Swift": [("Swift", "cs")],  # exclut SWIFT (réseau bancaire, tout en capitales)
    "MATLAB": [("matlab", "ci")],
    "SAS": [("SAS", "strict")],
    "Stata": [("stata", "ci")],
    "VBA": [("vba", "ci")],
    "Bash": [("bash", "ci")],
    # --- Data engineering / big data -------------------------------------------
    "Spark": [("apache spark", "ci"), ("Spark", "cs"), ("SPARK", "cs")],
    "PySpark": [("pyspark", "ci")],
    "Hadoop": [("hadoop", "ci")],
    "Hive": [("hive", "ci")],
    "HBase": [("hbase", "ci")],
    "Kafka": [("kafka", "ci")],
    "Flink": [("flink", "ci")],
    "NiFi": [("nifi", "ci")],
    "Airflow": [("airflow", "ci")],
    "Dagster": [("dagster", "ci")],
    "dbt": [("dbt", "ci")],
    "ETL": [("etl", "ci")],
    "ELT": [("elt", "ci")],
    "Talend": [("talend", "ci")],
    "Informatica": [("informatica", "ci")],
    "SSIS": [("ssis", "ci")],
    "SSAS": [("ssas", "ci")],
    "SSRS": [("ssrs", "ci")],
    "Matillion": [("matillion", "ci")],
    "Fivetran": [("fivetran", "ci")],
    "Airbyte": [("airbyte", "ci")],
    "Prefect": [("Prefect", "cs")],
    "Delta Lake": [(r"delta ?lake", "ci")],
    "Iceberg": [("apache iceberg", "ci"), ("Iceberg", "cs")],
    "Parquet": [("Parquet", "cs")],  # 'parquet' minuscule = mot français courant
    "Pandas": [("pandas", "ci")],
    "NumPy": [("numpy", "ci")],
    "Polars": [("polars", "ci")],
    "Dask": [("dask", "ci")],
    "Jupyter": [("jupyter", "ci")],
    # --- Cloud ------------------------------------------------------------------
    "AWS": [(r"aws|amazon web services", "ci")],
    "GCP": [(r"gcp|google cloud", "ci")],
    "Azure": [("azure", "ci")],
    "S3": [("s3", "ci")],
    "EC2": [("ec2", "ci")],
    "EMR": [("EMR", "cs")],
    "Glue": [("aws glue", "ci"), ("Glue", "cs")],
    "Lambda": [("aws lambda", "ci"), ("Lambda", "cs")],
    "Kinesis": [("kinesis", "ci")],
    "Redshift": [("redshift", "ci")],
    "SageMaker": [("sagemaker", "ci")],
    "Vertex AI": [(r"vertex ?ai", "ci")],
    "BigQuery": [(r"big ?query", "ci")],
    "Dataflow": [("dataflow", "ci")],
    "Pub/Sub": [(r"pub[/ ]?sub", "ci")],
    "Composer": [("cloud composer", "ci")],  # 'composer' seul = verbe français
    "Azure ML": [(r"azure ml|azure machine learning", "ci")],
    "Synapse": [("synapse", "ci")],
    "Fabric": [("microsoft fabric", "ci"), ("Fabric", "cs")],
    "Data Factory": [("azure data factory", "ci"), ("ADF", "cs")],
    "Databricks": [("databricks", "ci")],
    "Snowflake": [("snowflake", "ci")],
    "Terraform": [("terraform", "ci")],
    "Docker": [("docker", "ci")],
    "Kubernetes": [(r"kubernetes|k8s", "ci")],
    "Ansible": [("ansible", "ci")],
    "Azure DevOps": [(r"azure devops", "ci")],
    # --- Bases de données --------------------------------------------------------
    "PostgreSQL": [(r"postgres(?:ql)?", "ci")],
    "MySQL": [("mysql", "ci")],
    "MariaDB": [("mariadb", "ci")],
    "SQL Server": [(r"sql[- ]server", "ci")],
    "Oracle": [("oracle", "ci")],
    "MongoDB": [(r"mongo ?db", "ci")],
    "DynamoDB": [(r"dynamo ?db", "ci")],
    "Cassandra": [("cassandra", "ci")],
    "Redis": [("redis", "ci")],
    "Neo4j": [("neo4j", "ci")],
    "Elasticsearch": [(r"elastic ?search", "ci"), ("ELK", "cs")],
    "Teradata": [("teradata", "ci")],
    "ClickHouse": [("clickhouse", "ci")],
    "DuckDB": [(r"duck ?db", "ci")],
    "SQLite": [("sqlite", "ci")],
    # --- BI / dataviz -------------------------------------------------------------
    "Power BI": [(r"power[- ]?bi", "ci")],
    "Tableau": [(r"Tableau(?! de [Bb]ord)", "cs")],  # 'tableau (de bord)' = mot français
    "Qlik": [(r"qlik(?: ?sense|view)?", "ci")],
    "Looker": [(r"looker(?! ?studio)", "ci")],
    "Looker Studio": [(r"looker ?studio|google data studio", "ci")],
    "Metabase": [("metabase", "ci")],
    "Superset": [("superset", "ci")],
    "Grafana": [("grafana", "ci")],
    "Prometheus": [("prometheus", "ci")],
    "Kibana": [("kibana", "ci")],
    "Cognos": [("cognos", "ci")],
    "MicroStrategy": [(r"micro ?strategy", "ci")],
    "Business Objects": [(r"business ?objects?", "ci")],
    "Spotfire": [("spotfire", "ci")],
    "Excel": [("Excel", "cs"), ("EXCEL", "cs")],  # 'excel' minuscule = verbe anglais
    "Power Query": [(r"power ?query", "ci")],
    "Power Apps": [(r"power ?apps", "ci")],
    "Power Automate": [(r"power ?automate", "ci")],
    "DAX": [("DAX", "strict")],  # exclut la ville de Dax (casse) et collages
    "Matplotlib": [("matplotlib", "ci")],
    "Seaborn": [("seaborn", "ci")],
    "Plotly": [("plotly", "ci")],
    "Streamlit": [("streamlit", "ci")],
    "GA4": [("ga4", "ci")],
    "Google Analytics": [(r"google analytics", "ci")],
    "A/B testing": [(r"a/?b[- ]?test\w*", "ci")],
    # --- ML / data science ----------------------------------------------------------
    "Machine Learning": [(r"machine[- ]learning|apprentissage automatique", "ci")],
    "Deep Learning": [(r"deep[- ]learning|apprentissage profond", "ci")],
    "scikit-learn": [(r"scikit[- ]?learn|sklearn", "ci")],
    "TensorFlow": [(r"tensor ?flow", "ci")],
    "PyTorch": [("pytorch", "ci")],
    "Keras": [("keras", "ci")],
    "XGBoost": [(r"xg ?boost", "ci")],
    "LightGBM": [(r"light ?gbm", "ci")],
    "CatBoost": [(r"cat ?boost", "ci")],
    "MLflow": [(r"ml ?flow", "ci")],
    "MLOps": [(r"ml ?ops", "ci")],
    "AutoML": [(r"auto ?ml", "ci")],
    "NLP": [(r"nlp|natural language processing"
             r"|traitement (?:automatique )?du langage(?: naturel)?", "ci")],
    "Computer Vision": [(r"computer vision|vision par ordinateur", "ci")],
    "OpenCV": [("opencv", "ci")],
    "OCR": [("ocr", "ci")],
    "spaCy": [("spacy", "ci")],
    "NLTK": [("nltk", "ci")],
    "CUDA": [("cuda", "ci")],
    "ONNX": [("onnx", "ci")],
    "Selenium": [("selenium", "ci")],
    # --- IA générative / LLM -----------------------------------------------------------
    "Hugging Face": [(r"hugging ?face", "ci")],
    "transformers": [("transformers", "ci")],  # pas 'transformer' (verbe français)
    "CamemBERT": [("CamemBERT", "cs")],  # 'camembert' minuscule = fromage / graphique
    "BERT": [("BERT", "cs")],
    "GPT": [(r"chat ?gpt", "ci"), (r"gpt(?:-\w+)?", "ci")],
    "LLM": [(r"llms?|large language models?|grands? mod[èe]les? de langage", "ci")],
    "Claude": [("Claude", "cs")],
    "Mistral": [("Mistral", "cs")],
    "Gemini": [("Gemini", "cs")],
    "OpenAI": [("openai", "ci")],
    "Anthropic": [("anthropic", "ci")],
    "Copilot": [("copilot", "ci")],  # 'copilote' bloqué par la frontière de mot
    "Llama": [(r"LLaMA|Llama", "cs")],
    "LangChain": [(r"lang ?chain", "ci")],
    "LlamaIndex": [(r"llama[- ]?index", "ci")],
    "RAG": [("RAG", "strict"), (r"retrieval[- ]augmented generation", "ci")],
    "prompt engineering": [(r"prompt engineering|ing[ée]nierie (?:de |du )?prompts?", "ci")],
    "fine-tuning": [(r"fine[- ]?tuning", "ci")],
    "embeddings": [(r"embeddings?", "ci")],
    "vector database": [(r"vector (?:database|db|store)s?"
                         r"|bases? (?:de donn[ée]es )?vectorielles?", "ci")],
    "Pinecone": [("pinecone", "ci")],
    "Weaviate": [("weaviate", "ci")],
    "Chroma": [(r"chroma ?db", "ci"), ("Chroma", "cs")],
    "FAISS": [("faiss", "ci")],
    "Qdrant": [("qdrant", "ci")],
    "Milvus": [("milvus", "ci")],
    # --- DevOps / outillage ---------------------------------------------------------------
    "Git": [("git", "ci")],
    "GitHub": [("github", "ci")],
    "GitLab": [("gitlab", "ci")],
    "Bitbucket": [("bitbucket", "ci")],
    "CI/CD": [(r"ci ?/ ?cd|ci[- ]cd|cicd|int[ée]gration continue", "ci")],
    "Jenkins": [("jenkins", "ci")],
    "Linux": [("linux", "ci")],
    "Datadog": [("datadog", "ci")],
    "Splunk": [("splunk", "ci")],
    "JIRA": [("jira", "ci")],
    "Confluence": [("Confluence", "cs")],
    "Agile": [("agile", "ci")],
    "Scrum": [("scrum", "ci")],
    "Kanban": [("kanban", "ci")],
    "SAFe": [("SAFe", "strict")],  # 'safe' minuscule = mot anglais
    # --- Web / API --------------------------------------------------------------------------
    "FastAPI": [(r"fast ?api", "ci")],
    "Flask": [("flask", "ci")],
    "Django": [("django", "ci")],
    "React": [(r"react\.?js", "ci"), ("React", "cs")],  # 'react' minuscule = verbe anglais
    "Node.js": [(r"node\.?js|node js", "ci")],
    "Angular": [("angular", "ci")],
    "Vue.js": [(r"vue\.?js", "ci")],  # jamais 'vue' seule (mot français)
    "Spring Boot": [(r"spring ?boot", "ci")],
    "GraphQL": [("graphql", "ci")],
    "REST": [(r"rest(?:ful)? apis?|apis? rest", "ci"), ("REST", "cs")],
    "API": [(r"apis?", "ci")],
    "Microservices": [(r"micro[- ]?services?", "ci")],
    # --- Entreprise / gouvernance -------------------------------------------------------------
    "Salesforce": [("salesforce", "ci")],
    "SAP": [("SAP", "cs")],
    "Dynamics": [(r"dynamics ?365|microsoft dynamics", "ci"), ("Dynamics", "cs")],
    "Semarchy": [("semarchy", "ci")],
    "Collibra": [("collibra", "ci")],
    "Alation": [("alation", "ci")],
    "DataGalaxy": [(r"data ?galaxy", "ci")],
    "Great Expectations": [("Great Expectations", "cs")],
    "Soda": [("Soda", "cs")],
    "Monte Carlo": [(r"monte[- ]carlo", "ci")],
    "data contract": [(r"data contracts?", "ci")],
    "RGPD": [(r"rgpd|gdpr", "ci")],
    "DAMA": [("DAMA", "cs")],
    "MDM": [("MDM", "cs"), (r"master data management", "ci")],
    "Dataiku": [("dataiku", "ci")],
    "Alteryx": [("alteryx", "ci")],
    "KNIME": [("knime", "ci")],
}


def _compile(pattern: str, mode: str) -> re.Pattern[str]:
    """Compile une variante avec ses frontières de mots selon le mode."""
    if mode == "strict":
        return re.compile(_STRICT_B + "(?:" + pattern + ")" + _STRICT_E)
    flags = re.IGNORECASE if mode == "ci" else 0
    return re.compile(_DEFAULT_B + "(?:" + pattern + ")" + _DEFAULT_E, flags)


_COMPILED: list[tuple[str, tuple[re.Pattern[str], ...]]] = [
    (canon, tuple(_compile(p, m) for p, m in variants))
    for canon, variants in LEXICON.items()
]


def _evidence(text: str, start: int, end: int) -> str:
    """Fenêtre de ±EVIDENCE_WINDOW caractères autour du span [start:end)."""
    return text[max(0, start - EVIDENCE_WINDOW):end + EVIDENCE_WINDOW]


def extract_skills(text: str) -> list[tuple[str, str]]:
    """Texte libre → [(skill canonique, evidence)] — au plus une entrée par skill.

    Le span matché et l'evidence sont des substrings exacts de `text`.
    """
    if not text:
        return []
    found: list[tuple[str, str]] = []
    for canon, patterns in _COMPILED:
        for pattern in patterns:
            m = pattern.search(text)
            if m:
                found.append((canon, _evidence(text, m.start(), m.end())))
                break  # premier match suffisant pour ce skill
    return found


def extract_for_all(db_path: Path | str = DB_PATH) -> dict:
    """Extrait les skills de toutes les offres et remplit la table skills (method='lexicon').

    Idempotent : les lignes method='lexicon' existantes sont supprimées d'abord.
    Texte analysé = title + ' ' + (snippet ou '') — JAMAIS raw_text (cartes des
    offres voisines des pages liste : attribution faussée, cf. docstring module).
    """
    conn = get_conn(db_path)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")  # autres modules possibles en parallèle
        offers = conn.execute(
            "SELECT id, source, title, snippet FROM offers ORDER BY id"
        ).fetchall()
        rows: list[tuple[int, str, str, str]] = []
        offers_with_skill = {"wttj": 0, "indeed": 0}
        for offer in offers:
            text = (offer["title"] or "") + " " + (offer["snippet"] or "")
            found = extract_skills(text)
            if found:
                offers_with_skill[offer["source"]] += 1
            rows.extend((offer["id"], skill, "lexicon", evidence) for skill, evidence in found)

        conn.execute("DELETE FROM skills WHERE method = 'lexicon'")
        conn.executemany(
            "INSERT OR IGNORE INTO skills(offer_id, skill, method, evidence) VALUES (?, ?, ?, ?)",
            rows,
        )
        conn.commit()

        # Top 25 (agrégat : exclut is_twin_dup=1, cf. SPEC §6).
        top25 = [
            (r["skill"], r["n"])
            for r in conn.execute(
                "SELECT s.skill, COUNT(*) AS n FROM skills s"
                " JOIN offers o ON o.id = s.offer_id"
                " WHERE s.method = 'lexicon' AND o.is_twin_dup = 0"
                " GROUP BY s.skill ORDER BY n DESC, s.skill ASC LIMIT 25"
            )
        ]
        stats = {
            "lexicon_size": len(LEXICON),
            "offers_scanned": len(offers),
            "rows_inserted": len(rows),
            "offers_with_skill": offers_with_skill,
            "offers_with_skill_total": sum(offers_with_skill.values()),
            "top25_excl_twin_dup": top25,
        }
        logger.info("skills_lexicon: %s", json.dumps(stats, ensure_ascii=False))
        return stats
    finally:
        conn.close()


def main() -> None:
    """Point d'entrée CLI : extraction sur la DB réelle + rapport."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    stats = extract_for_all()
    logger.info("Lexique : %d skills | offres scannées : %d | lignes insérées : %d",
                stats["lexicon_size"], stats["offers_scanned"], stats["rows_inserted"])
    logger.info("Offres avec >=1 skill : %d (wttj=%d, indeed=%d)",
                stats["offers_with_skill_total"],
                stats["offers_with_skill"]["wttj"], stats["offers_with_skill"]["indeed"])
    for rank, (skill, n) in enumerate(stats["top25_excl_twin_dup"], start=1):
        logger.info("top25 #%2d %-20s %5d offres", rank, skill, n)


if __name__ == "__main__":
    main()
