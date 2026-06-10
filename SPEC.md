# SPEC CartoIA — contrat technique inter-modules (v1, figé)

> Toute déviation par rapport à ce document doit être justifiée dans `ENGINEERING_NOTES.md`.
> Règle absolue anti-hallucination : aucun chiffre, skill ou fait n'est inventé — tout est
> dérivé des données sur disque ou marqué explicitement comme absent (NULL).

## 1. Projet

**CartoIA** — l'observatoire conversationnel du marché Data/IA en Île-de-France.
Agent IA (extraction structurée + RAG hybride + agent multi-outils) construit sur le
dataset propriétaire : 2171 offres WTTJ + 5752 offres Indeed, scrapées et vivantes (tâche 6h).

## 2. Arborescence (chaque module possède SES fichiers, ne pas toucher aux autres)

```
projet/
├── SPEC.md                      ← ce fichier
├── README.md                    ← docs (rédigé en dernier)
├── ENGINEERING_NOTES.md         ← décisions d'archi (rédigé en dernier)
├── requirements.txt             ← base (déjà écrit)
├── requirements-embeddings.txt  ← optionnel (sentence-transformers/torch)
├── pyproject.toml               ← déjà écrit
├── .gitignore                   ← déjà écrit
├── .venv/                       ← venv Python 3.11 (hors git)
├── data/
│   ├── cartoia.db               ← SQLite générée (hors git)
│   ├── reference/               ← caches versionnés (geocode, lexique skills)
│   │   ├── communes_geo.json    ← cache géocodage BAN {city_canon: {lat, lon, insee, dept}}
│   │   └── (autres caches)
│   ├── golden/golden_set.jsonl  ← jeu d'éval doré annoté
│   └── index/                   ← index RAG (npy/pkl, hors git)
├── src/cartoia/
│   ├── __init__.py
│   ├── config.py                ← déjà écrit, NE PAS MODIFIER
│   ├── db.py                    ← déjà écrit (connexion + DDL), NE PAS MODIFIER
│   ├── ingest/
│   │   ├── __init__.py
│   │   ├── salary.py            ← parsing salaire FR texte libre + annualisation
│   │   ├── dates.py             ← dates relatives Indeed → ISO
│   │   ├── triage.py            ← famille weak-label depuis le titre (regex)
│   │   └── build_db.py          ← consolidation → SQLite (point d'entrée python -m cartoia.ingest.build_db)
│   ├── enrich/
│   │   ├── __init__.py
│   │   ├── skills_lexicon.py    ← lexique ~180 skills + extraction déterministe → table skills
│   │   ├── geocode.py           ← géocodage BAN des communes → table communes
│   │   └── extract_llm.py       ← extraction structurée LLM (Pydantic + evidence_span)
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── index.py             ← build index BM25 (+ dense si sentence-transformers dispo)
│   │   └── search.py            ← recherche hybride (RRF), API: search(query, k=10, filters=None)
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── llm.py               ← backend multi : anthropic | ollama | none (auto-détection)
│   │   ├── tools.py             ← sql_query, rag_search, geo_distance, salary_stats
│   │   ├── react.py             ← boucle agent (tool_use natif Anthropic / JSON ReAct Ollama)
│   │   └── router.py            ← fallback déterministe sans LLM (regex intent → tools)
│   ├── evals/
│   │   ├── __init__.py
│   │   ├── golden.py            ← chargement/validation jeu doré
│   │   └── metrics.py           ← précision/rappel par champ + taux hallucination (evidence_span)
│   └── matching/
│       ├── __init__.py
│       └── match.py             ← profil texte libre ↔ offres (skills overlap + similarité)
├── app/
│   ├── api.py                   ← FastAPI read-only (uvicorn app.api:app)
│   └── ui.py                    ← Streamlit (streamlit run app/ui.py)
├── tests/
│   ├── test_salary.py
│   ├── test_dates.py
│   ├── test_build_db.py         ← tests de cohérence sur comptages de référence (§7)
│   └── (un test par module)
├── scripts/
│   └── build_all.ps1            ← venv → build_db → enrich → index → tests
└── vision/
    └── README.md                ← module Vision = backlog stub documenté (hors v1)
```

## 3. Sources de données (lecture seule, ne jamais modifier)

SOURCES_DIR résolu par `config.py` : env `CARTOIA_SOURCES_DIR` > `data/sources_dir.txt`
(gitignoré) > `data/raw/`.

| Source | Chemin | Format |
|---|---|---|
| WTTJ | `<SOURCES_DIR>/Welcome-to-the-Jungle/data/catinfo2.json` | array[2171] |
| Indeed | `<SOURCES_DIR>/Indeed/data/indeed-catinfo.json` | objet {jk → offre}, 5752 |
| Twins | `<SOURCES_DIR>/_cross-site/cross-site.json` | `{byUrl: {url → {otherSite, otherUrl, otherTitle, otherCompany, otherTier, sim}}}` |
| Texte brut | `<SOURCES_DIR>/Welcome-to-the-Jungle/data/catalogue-raw*.json` | array[{url, text}] — chunks de page LISTE (~400-500 car, bruités, PAS des descriptions) |

Schéma WTTJ (vérifié) : `url, name, contract, remote, date (ISO), city, exp, edu,
profession{cs,en,es,fr,sk}, salMin, salMax, salPer, salCur, remoteRaw, ctRaw, applyUrl, ats, status`.
Schéma Indeed (vérifié) : `jk, title, company, loc, city, state, jobTypes[], salary (texte libre),
date (relative), remote (bool), sponsored, snippet, url, kw`.

## 4. Schéma SQLite (DDL dans src/cartoia/db.py — déjà écrit, source de vérité)

```sql
CREATE TABLE offers (
  id INTEGER PRIMARY KEY,
  source TEXT NOT NULL CHECK(source IN ('wttj','indeed')),
  source_id TEXT NOT NULL,          -- url WTTJ | jk Indeed
  url TEXT NOT NULL,
  apply_url TEXT,
  title TEXT NOT NULL,
  company TEXT,
  contract TEXT,                    -- canon: CDI|CDD|Stage|Alternance|Freelance|VIE|Interim|NULL
  contract_raw TEXT,
  remote TEXT,                      -- canon: sur_site|partiel|occasionnel|total|NULL
  city TEXT,                        -- valeur brute
  city_canon TEXT,                  -- trim/casse normalisée (ex: 'Paris')
  date_posted TEXT,                 -- ISO YYYY-MM-DD ou NULL
  date_precision TEXT,              -- 'exact'|'approx'|'floor30'|NULL
  exp_level TEXT,                   -- brut WTTJ (LESS_THAN_6_MONTHS..) ou NULL
  edu_level TEXT,
  profession_fr TEXT,               -- taxonomie WTTJ fr (18 valeurs) ou NULL
  family TEXT,                      -- weak label: DS_ML|IA_GEN|DATA_ENG|BI|DATA_PRODUCT|AUTRE
  sal_raw TEXT,                     -- chaîne source
  sal_min_annual REAL, sal_max_annual REAL, sal_mid_annual REAL,
  sal_parse_method TEXT,            -- 'wttj_struct'|'indeed_regex'|'rejected'|NULL
  snippet TEXT,
  raw_text TEXT,                    -- chunk catalogue-raw (WTTJ uniquement, bruité)
  kw TEXT, ats TEXT, status INTEGER, sponsored INTEGER,
  twin_url TEXT,                    -- url de l'offre jumelle sur l'autre site
  is_twin_dup INTEGER NOT NULL DEFAULT 0,  -- 1 = doublon Indeed d'un twin WTTJ (exclu des agrégats)
  UNIQUE(source, source_id)
);
CREATE TABLE skills (
  offer_id INTEGER NOT NULL REFERENCES offers(id),
  skill TEXT NOT NULL,              -- nom canonique du lexique
  method TEXT NOT NULL,             -- 'lexicon'|'llm'
  evidence TEXT,                    -- span exact du texte source
  UNIQUE(offer_id, skill, method)
);
CREATE TABLE communes (
  city_canon TEXT PRIMARY KEY,
  insee TEXT, dept TEXT, lat REAL, lon REAL,
  geocode_score REAL                -- score BAN, NULL si non géocodé
);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);  -- ex: scan_date_indeed, build_ts, counts JSON
```

Accès DB : `from cartoia.db import get_conn, init_db` (sqlite3 stdlib, `Row` factory).

## 5. Règles de parsing (déterministes, testées)

### 5.1 Salaire Indeed (texte libre FR, 1686 chaînes attendues ±)
Regex tolérantes : espaces insécables (` `, ` `, espace), virgule décimale, formats :
- `De 45 000 € à 50 000 € par an` → min/max
- `70 000 € par an` → min=max
- `À partir de 60 000 € par an` → min seul
- `Jusqu'à 55 000 € par an` → max seul
- Périodes : `par an` | `par mois` | `par jour` | `de l'heure` | `par heure` | `par semaine`
### 5.2 Annualisation (hypothèses documentées)
- mensuel × 12 ; journalier × 218 (jours ouvrés facturables) ; horaire × 1820 (35 h × 52) ; hebdo × 52.
- WTTJ : salMin/salMax numériques + salPer ∈ {yearly, monthly, daily} → même annualisation.
- Garde-fous : sal_mid_annual < 3 000 ou > 400 000 → `sal_parse_method='rejected'`, valeurs NULL.
  (NE PAS rejeter les bas salaires d'alternance/stage : 5 900 €/an est légitime.)
### 5.3 Dates Indeed (100 % relatives)
Référence = `scan_date` = mtime du fichier indeed-catinfo.json (stocké dans meta).
- `il y a N jours` → scan_date − N, precision='approx'
- `il y a 30+ jours` → scan_date − 30, precision='floor30' (borne basse, EXCLU des axes temporels)
- `Publié à l'instant` / `Aujourd'hui` → scan_date, precision='approx'
- WTTJ `date` ISO → precision='exact'
### 5.4 Canonisation contrat
WTTJ contract déjà propre (CDI/Stage/Alternance/CDD/Freelance/VIE). Indeed jobTypes[] :
`CDI→CDI, CDD→CDD, Stage→Stage, Alternance|Contrat pro|Apprentissage→Alternance,
Indépendant / freelance→Freelance, Intérim→Interim, Temps plein|Temps partiel seuls→NULL`
(contract_raw garde la valeur source jointe par '|').
### 5.5 Remote
WTTJ remoteRaw : `no→sur_site, punctual→occasionnel, partial→partiel, fulltime→total`.
Indeed remote bool : true→`total`? NON — Indeed ne précise pas : true→'partiel_ou_total' interdit ;
décision : true→`remote='oui_non_precise'`, false→NULL. Documenter.
### 5.6 Dédup cross-site
cross-site.json byUrl : pour chaque paire WTTJ↔Indeed, l'offre **Indeed** reçoit
`is_twin_dup=1` (la WTTJ, plus riche, est la golden record) et les deux reçoivent twin_url.
### 5.7 Famille (weak label, triage.py)
Regex ordonnées sur le titre (premier match gagne) :
1. IA_GEN : `\b(genai|gen ai|ia g[ée]n[ée]rative|llm|rag|prompt|agent(ique)?s? ia|nlp|computer vision|vision)\b`
2. DS_ML : `\b(data scien|machine learning|ml engineer|ia\b|intelligence artificielle|deep learning|mlops)\b`
3. DATA_ENG : `\b(data engineer|ing[ée]nieur (data|donn[ée]es)|etl|big data|dataops|cloud data)\b`
4. BI : `\b(bi\b|business intelligence|data analyst|d[ée]cisionnel|dataviz|power bi|tableau|analytics engineer)\b`
5. DATA_PRODUCT : `\b(data (product|steward|governance|gouvernance|manager|quality|qualit[ée])|master data|mdm)\b`
6. sinon AUTRE.
Toujours présenté comme **weak/curated label** (jamais "ground truth" — la taxonomie propre = profession_fr).

## 6. Contrats d'API inter-modules

- `cartoia.rag.search.search(query: str, k: int = 10, filters: dict | None = None) -> list[dict]`
  retourne `[{offer_id, title, company, city, url, score, snippet}]`. BM25 toujours dispo ;
  dense ajouté si `data/index/embeddings.npy` existe. Fusion RRF.
- `cartoia.agent.llm.get_backend() -> LLMBackend` avec `.complete(messages, tools=None) -> ...`
  Auto-détection : `ANTHROPIC_API_KEY` → Anthropic (`claude-haiku-4-5-20251001` par défaut,
  override env `CARTOIA_MODEL`) ; sinon Ollama `http://localhost:11434` (modèle env
  `CARTOIA_OLLAMA_MODEL`, défaut `hermes3:3b`) ; sinon `none`.
- `cartoia.agent.react.ask(question: str, max_steps: int = 6) -> {answer, steps, sources}`
  Si backend none → `cartoia.agent.router.answer(question)` (déterministe).
- Outils (tools.py), signatures stables :
  - `sql_query(sql: str) -> list[dict]` — garde-fou : SELECT uniquement, LIMIT 200 forcé,
    interdits : PRAGMA/ATTACH/INSERT/UPDATE/DELETE/DROP/;
  - `rag_search(query: str, k: int = 8) -> list[dict]`
  - `geo_distance(city: str) -> {city, lat, lon, km_from_ref}` (haversine, REF_POINT configurable, défaut centre de Paris)
  - `salary_stats(family: str | None, contract: str | None, city: str | None) -> {n, p25, p50, p75, min, max}`
    (exclut is_twin_dup=1 et sal_parse_method='rejected'/NULL)
- Agrégats : TOUJOURS exclure `is_twin_dup=1`. Couverture salariale TOUJOURS affichée à côté
  de toute stat salaire.

## 7. Comptages de référence (tests de cohérence — à VÉRIFIER depuis le disque, pas à forcer)

Attendus (vérifiés le 2026-06-09/10) : WTTJ total=2171, status 200=2164 ; contrats CDI=1417,
Stage=336, Alternance=326, CDD=61, Freelance=21, VIE=3 ; Paris=1216 ; profession_fr=18 valeurs
distinctes non vides ; ats external=1457, wkit=490, kombo=217, vide/undefined=7.
Indeed total=5752 ; salary non vide≈1686 ; snippet non vide≈4561.
Les tests figent les comptages EXACTS observés au premier build (lus depuis la table meta),
tolérance 0 — si la source change, le test échoue et on met à jour consciemment.

## 8. Conventions de code

- Python 3.11, UTF-8 explicite partout (`open(..., encoding='utf-8')`), `pathlib.Path`.
- Type hints, docstrings courtes en français, `logging` (pas de print dans les libs).
- Aucune dépendance hors requirements.txt sans accord. `sentence-transformers` est OPTIONNEL :
  tout code l'utilisant doit dégrader proprement (try/except ImportError).
- Windows : pas de chemins en dur hors config.py ; toujours `cartoia.config`.
- Chaque module exécutable : `python -m cartoia.enrich.geocode` etc.
- Tests pytest sans réseau (mocker BAN) sauf marqueur `@pytest.mark.network`.
