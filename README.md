# CartoIA — l'observatoire conversationnel du marché Data/IA en Île-de-France

> **J'ai construit l'observatoire conversationnel du marché sur lequel je postule.**
> CartoIA est un agent IA (extraction structurée + RAG hybride + 4 outils) construit sur un
> dataset propriétaire : **2 171 offres Welcome to the Jungle + 5 752 offres Indeed**, scrapées
> par mes soins et maintenues vivantes par une tâche planifiée toutes les 6 h.
> On lui pose une question en français ; il interroge la base SQLite, l'index de recherche
> hybride et le géocodage — **chaque chiffre est traçable jusqu'à la donnée source, rien n'est
> inventé** (champ absent = NULL, jamais une valeur plausible).

---

## Ce que ça fait — exemples réels

Sorties **réelles** du système (router déterministe, rejouées le 2026-06-10 sur la base courante) :

**« Quel est le salaire d'un data engineer ? »**

> Salaire annuel pour famille DATA_ENG : médiane 53 250 € (p25 42 250 € – p75 68 125 €,
> min 8 400 €, max 174 400 €). Couverture salariale : 72 offres avec salaire sur 298 offres
> correspondantes (24.2 %), hors doublons cross-site.
>
> *Outil utilisé : `salary_stats(family='DATA_ENG')` — la couverture est TOUJOURS affichée
> à côté d'une stat salaire (biais de sélection assumé, voir Limites).*

**« Combien d'offres en alternance à Paris ? »**

> 100 offres pour contrat Alternance, à Paris (hors doublons cross-site, base 2171 WTTJ + 5752 Indeed).
>
> *Outil : `sql_query` — requête SQL tracée dans les steps, vérifiable.*

**« Top 10 compétences en BI »**

> 1. Power BI (43 offres) 2. SAP (8) 3. Tableau (7) 4. Fabric (7) 5. SQL (5) 6. GCP (5)
> 7. Business Objects (4) 8. Azure (4) 9. Dataiku (3) 10. Alteryx (3)
>
> *Skills extraits par lexique déterministe, chaque ligne porte une `evidence` = span exact du texte source.*

**« Offres data science près de Saint-Denis »**

> 443 offres (famille DS_ML) dans un rayon de 10 km autour de Saint-Denis (47 communes géocodées
> dans le rayon), hors doublons cross-site. Exemples : Data scientist F/H — COVEA (Paris),
> Stage Data Scientist H-F F-H — Safran (Colombes)… [5 URLs citées]
>
> *Outils : haversine sur les communes géocodées BAN + `sql_query`, sources = URLs des offres.*

Avec une clé Anthropic (ou un Ollama local), la même question passe par la boucle agent
(`react.ask`) avec tool use natif ; sans LLM, le router déterministe garantit que la démo
fonctionne toujours.

---

## Architecture

```mermaid
flowchart LR
    subgraph SRC["Sources scrapees (tache 6h, lecture seule)"]
        W["WTTJ catinfo2.json (2171)"]
        I["Indeed indeed-catinfo.json (5752)"]
        X["cross-site.json (twins)"]
        R["catalogue-raw*.json (chunks)"]
    end
    SRC --> ING["ingest.build_db : parsing salaire FR, dates relatives, triage familles, dedup twins"]
    ING --> DB[("SQLite data/cartoia.db : 7923 offres")]
    DB --> SK["enrich.skills_lexicon : lexique 209 skills + evidence"]
    DB --> GEO["enrich.geocode : API BAN, 308 communes"]
    DB --> IDX["rag.index : BM25 + dense optionnel"]
    SK --> DB
    GEO --> DB
    IDX --> RAGIDX[("data/index : bm25.pkl + embeddings.npy")]
    DB --> AG["Agent 4 outils : sql_query, rag_search, geo_distance, salary_stats"]
    RAGIDX --> AG
    AG --> UI["Streamlit (6 pages)"]
    AG --> API["FastAPI read-only (6 endpoints)"]
```

- **Ingestion** (`cartoia.ingest`) : consolidation des 4 sources JSON → SQLite. Parsing
  déterministe et testé : salaires FR en texte libre (regex tolérantes, annualisation
  ×12/×218/×1820/×52, bornes de rejet 3 000–400 000 €/an), dates relatives Indeed
  (« il y a N jours » → ISO via la date de scan), triage en familles par regex sur le titre
  (**weak labels**, jamais présentés comme vérité terrain).
- **Enrichissement** (`cartoia.enrich`) : extraction de skills par lexique (209 entrées
  canoniques, evidence = span exact), géocodage des communes via l'API BAN (cache versionné,
  0 appel HTTP en relance), extraction LLM optionnelle validée par evidence_span.
- **RAG** (`cartoia.rag`) : BM25 (rank-bm25) + couche dense optionnelle
  (`paraphrase-multilingual-MiniLM-L12-v2`, matrice 7923×384 L2-normalisée), fusion RRF,
  dédup twins à la recherche.
- **Agent** (`cartoia.agent`) : backend à 3 niveaux — API Anthropic (tool use natif) →
  Ollama local → **router déterministe sans LLM** (regex d'intentions → mêmes outils).
  Garde-fous SQL : SELECT uniquement, LIMIT forcé, mots-clés d'écriture interdits.
- **Restitution** (`app/`) : UI Streamlit 6 pages (Vue marché, Salaires, Compétences,
  Chat CartoIA, Où je me situe, Qualité & méthode) + API FastAPI read-only.

Les décisions d'architecture (et leurs limites) sont défendues dans
[ENGINEERING_NOTES.md](ENGINEERING_NOTES.md).

---

## Chiffres clés du dataset (vérifiés en base le 2026-06-10)

| Indicateur | Valeur observée |
|---|---|
| Offres totales | 7 923 (2 171 WTTJ + 5 752 Indeed) |
| Doublons cross-site (twins) | 273 offres Indeed marquées (3.4 %) → 7 650 offres hors doublons |
| Entreprises distinctes | 1 516 |
| Période (dates exactes WTTJ) | 2026-01-20 → 2026-06-09 |
| Salaires annualisés exploitables | 1 946 / 7 650 hors twins (**25.4 % de couverture**) |
| Skills extraits (lexicon) | 1 949 lignes, 147 skills distincts, 100 % avec evidence (0 NULL) |
| Top 5 skills (hors twins) | Python 151, Machine Learning 87, Power BI 81, Azure 72, SQL 71 |
| Communes géocodées (BAN) | 308 / 336 distinctes (96.9 % des offres avec ville sont géocodables) |
| Index RAG | 7 923 documents BM25 + embeddings denses 7923×384 |
| Familles (weak labels, hors twins) | AUTRE 5 898, DS_ML 758, BI 469, DATA_ENG 298, DATA_PRODUCT 115, IA_GEN 112 |

---

## Installation

Prérequis : Python 3.11, Windows (développé et testé sous Windows 11 ; les tests passent
aussi sous Linux — voir CI).

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .

# OPTIONNEL : couche dense du RAG (torch CPU ~200 Mo + modèle ~470 Mo).
# Sans elle, la recherche fonctionne en BM25 seul (dégradation propre).
.venv\Scripts\python.exe -m pip install -r requirements-embeddings.txt
```

> **Note sur les données** : les sources JSON (chemins dans `src/cartoia/config.py`) sont un
> dataset propriétaire scrapé localement, non versionné dans ce repo. Sans elles, la suite de
> tests reste verte (les tests dépendant des données se *skippent*), mais le build de la base
> nécessite les fichiers sources.

Build complet (DB → skills → géocodage → index → tests) :

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_all.ps1
```

---

## Usage

```powershell
$py = ".venv\Scripts\python.exe"

# Pipeline (idempotent, dans cet ordre — l'index RAG dépend des offer_ids de la DB)
& $py -m cartoia.ingest.build_db          # consolidation -> data/cartoia.db
& $py -m cartoia.enrich.skills_lexicon    # skills déterministes + evidence
& $py -m cartoia.enrich.geocode           # géocodage BAN (cache data/reference/)
& $py -m cartoia.rag.index                # BM25 (+ dense si sentence-transformers)

# Interfaces
& .venv\Scripts\streamlit.exe run app/ui.py        # UI 6 pages
& .venv\Scripts\uvicorn.exe app.api:app --reload   # API : /health /offers /stats/salary /skills/top /search /agent/ask

# Agent en CLI
& $py -m cartoia.agent.router "combien d'offres en alternance à Paris ?"   # sans LLM
& $py -m cartoia.agent.react  "combien d'offres en CDI ?"                  # avec LLM si dispo

# Extraction LLM optionnelle (validée par evidence_span) + évaluation
& $py -m cartoia.enrich.extract_llm --limit 50
& $py -m cartoia.evals.metrics --method lexicon    # ou --method llm

# Matching profil libre <-> offres
& $py -m cartoia.matching.match --profile "Data analyst, Python, SQL, Power BI" --k 10

# Tests
& $py -m pytest
```

### Variables d'environnement

| Variable | Effet | Défaut |
|---|---|---|
| `ANTHROPIC_API_KEY` | active le backend Anthropic (tool use natif) | absente |
| `CARTOIA_LLM` | force le backend : `auto`\|`anthropic`\|`ollama`\|`none` | `auto` |
| `CARTOIA_MODEL` | modèle Anthropic | `claude-haiku-4-5-20251001` |
| `CARTOIA_OLLAMA_URL` | URL du serveur Ollama local | `http://localhost:11434` |
| `CARTOIA_OLLAMA_MODEL` | modèle Ollama | `hermes3:3b` |

En mode `auto` : clé Anthropic → Anthropic ; sinon Ollama joignable → Ollama ; sinon le
**router déterministe** prend le relais (la démo ne dépend d'aucun LLM).

---

## Qualité mesurée (évaluation sur jeu doré)

Jeu doré : **60 offres réelles annotées** (`data/golden/golden_set.jsonl`), mix
stratifié salaires Indeed/WTTJ/sans salaire/cas limites rejetés. Annotations
assistées par IA puis validées programmatiquement (chaque skill annoté doit être
un substring du texte source) — à relire humainement avant usage en benchmark,
comme indiqué dans l'en-tête `_meta` du fichier.

`python -m cartoia.evals.metrics --method lexicon` (résultats observés) :

| Métrique | Valeur |
|---|---|
| Skills — précision | **1.000** (41 tp, 0 fp) |
| Skills — rappel | **0.854** (7 fn : composer, trino, celonis, gitops, devops ×3 — absents du lexique) |
| Skills — F1 | **0.921** |
| Salaire min/max — exactitude | 60/60 (tautologique pour la méthode lexicon : même parseur que l'ingestion ; le jeu doré prend son sens pour évaluer `--method llm`) |

Extraction LLM : chaque skill proposé par le LLM doit fournir un `evidence_span` retrouvé
**à l'identique** dans le texte source, sinon il est rejeté — le taux de rejet EST la métrique
d'hallucination. Run de démonstration (Ollama hermes3:3b, 1 offre) : 1 span proposé,
1 vérifié, 0 hallucination — échantillon minuscule, l'extraction massive est dans la roadmap.

Suite de tests : **184 passed, 0 failed** (pytest, Windows 11, Python 3.11 — comptage
observé le 2026-06-10).

---

## Limites assumées & honnêteté méthodo

Ces limites sont aussi affichées dans l'UI (page « Qualité & méthode », calculée en direct
depuis la base).

- **Couverture salariale : 25.4 %** (1 946 / 7 650 offres hors doublons). Toutes les stats
  salaire portent UNIQUEMENT sur les offres qui affichent un salaire — **fort biais de
  sélection**, c'est pourquoi n et couverture accompagnent systématiquement chaque stat.
- **Dates Indeed 100 % relatives** : « il y a N jours » est converti via la date de scan
  (mtime du fichier source). « il y a 30+ jours » → precision `floor30` = **borne basse**
  (l'offre peut être bien plus ancienne) : ces 3 635 offres sont **exclues de tout axe
  temporel**. Seules les dates WTTJ sont exactes (2 164).
- **Familles = weak labels** : regex ordonnées sur le titre, premier match gagne. Utile en
  agrégat, faillible offre par offre (77 % tombent en AUTRE : 5 898 / 7 650). La taxonomie propre du site
  est `profession_fr` (WTTJ uniquement, 18 valeurs).
- **`raw_text` WTTJ = chunks de pages LISTE** (~400-500 caractères, bruités), PAS des
  descriptions d'offres. Conséquence assumée : il est **exclu** de l'extraction de skills
  (un chunk peut contenir les skills de l'offre voisine) ; les skills WTTJ viennent du titre
  seul, d'où une couverture skills plus faible côté WTTJ.
- **Extraction LLM optionnelle et mesurée** : `method='llm'` n'écrit en base que des skills
  dont l'evidence est vérifiée caractère par caractère dans le texte source ; le run massif
  n'a pas été lancé (CPU local trop lent), la commande est prête.
- **Géocodage** : 28 libellés sans coordonnées (≈240 offres), dont « La Défense » (142) —
  quartiers/zones que la BAN ne résout pas en commune. Choix anti-hallucination : lat/lon
  NULL plutôt qu'une imputation manuelle.
- **Anti-hallucination partout** : champ absent = NULL ; 7 offres WTTJ en erreur 404 n'ont
  que `{url, status}` et restent quasi vides en base ; aucun chiffre n'est inventé ni imputé.

---

## Roadmap

1. **Extraction LLM en batch** sur les 7 923 offres avec une clé API (backend Anthropic
   implémenté), puis `evals.metrics --method llm` sur le jeu doré — la boucle d'évaluation
   est déjà en place.
2. **Embeddings denses systématiques** (actuellement optionnels, encodage CPU ~11 min)
   et élargissement du lexique (fn connus : Trino, Celonis, DevOps, GitOps, Composer).
3. **Module Vision** (v2) : CLIP zero-shot sur le bâti autour d'une zone d'étude IDF
   configurable croisé avec DVF —
   voir [vision/README.md](vision/README.md) (backlog honnête : objectif, pourquoi reporté,
   plan d'attaque).

---

## Arborescence

```
src/cartoia/
├── config.py, db.py        # chemins + schéma SQLite (source de vérité)
├── ingest/                 # salary.py, dates.py, triage.py, build_db.py
├── enrich/                 # skills_lexicon.py, geocode.py, extract_llm.py
├── rag/                    # index.py (BM25 + dense), search.py (RRF)
├── agent/                  # llm.py, tools.py, react.py, router.py
├── evals/                  # golden.py, metrics.py
└── matching/               # match.py
app/                        # ui.py (Streamlit), api.py (FastAPI)
tests/                      # 184 tests (parsers en dur partout, données locales en skipif)
scripts/build_all.ps1       # pipeline complet idempotent
vision/README.md            # backlog module Vision (v2)
```

---

## 🛰️ Plateforme CartoData IDF

Projet portfolio data/IA construit sur **un seul dataset** (le marché de l'emploi Data/IA d'Île-de-France que j'ai scrapé) — **un projet par famille de métier** :

- 🔧 [Data Engineering — Lakehouse ELT](https://github.com/mobel8/cartodata-data-engineering)
- 📊 [BI — Observatoire « Where do I fit? »](https://github.com/mobel8/cartodata-observatoire-bi)
- 🤖 [Data Science / ML — SalaryScope](https://github.com/mobel8/cartodata-salaryscope-ml)
- 🛡️ [Data Product / Gouvernance — DataTrust](https://github.com/mobel8/cartodata-datatrust-gouvernance)
- 💬 **IA générative / NLP — CartoIA — vous êtes ici**
