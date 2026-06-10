# RÉCAP — CartoIA (build du 2026-06-10)

## Résumé en 5 lignes

CartoIA, l'observatoire conversationnel du marché Data/IA d'Île-de-France, est **construit,
testé et fonctionnel** : 7 923 offres réelles (2 171 WTTJ + 5 752 Indeed) consolidées en
SQLite, enrichies (1 949 skills avec evidence, 308 communes géocodées BAN, 1 946 salaires
annualisés soit 25,4 % de couverture), interrogeables par un agent 4 outils (Anthropic →
Ollama → router déterministe), servies par une UI Streamlit 6 pages et une API FastAPI.
**184 tests pytest verts, 0 échec.** Lancer : `streamlit run app/ui.py` (port 8501).

## Ce qui a été construit

| Brique | Contenu | État |
|---|---|---|
| Ingestion (`cartoia.ingest`) | parsers salaire FR texte libre (×12/×218/×1820/×52, rejets 3k-400k), dates relatives Indeed (exact/approx/floor30), triage familles weak-label, dédup 273 twins (golden record WTTJ) | ✅ exécuté, testé |
| Skills (`enrich.skills_lexicon`) | lexique 209 entrées, 3 modes de casse anti-faux-positifs, evidence = span exact | ✅ 1 949 lignes, précision 1.0 / rappel 0.854 vs golden |
| Géocodage (`enrich.geocode`) | API BAN + cache versionné, secours anti-homonymes (Saint-Ouen→93, pas Loir-et-Cher) | ✅ 308/336 communes, contrôle de cohérence géocodage sur le point de référence |
| Extraction LLM (`enrich.extract_llm`) | Pydantic + evidence_span vérifié caractère par caractère = métrique d'hallucination | ✅ prêt ; run massif non lancé (CPU), démo 1 offre OK |
| RAG (`cartoia.rag`) | BM25 + dense (MiniLM multilingue 7923×384) + fusion RRF + dédup twins | ✅ index construit, recherches pertinentes vérifiées |
| Agent (`cartoia.agent`) | 4 outils (sql_query gardé SELECT-only, rag_search, geo_distance, salary_stats), backends anthropic/ollama/none | ✅ router déterministe vérifié sur 6 questions chiffrées |
| Évals (`cartoia.evals`) | golden 60 offres + métriques précision/rappel/F1 + validation programmatique | ✅ exécuté (F1 skills 0.921) |
| Matching (`cartoia.matching`) | profil libre ↔ offres (Jaccard skills + RAG), position salariale percentile | ✅ exécuté sur profils d'exemple |
| UI + API (`app/`) | Streamlit 6 pages + FastAPI 6 endpoints read-only | ✅ HTTP 200, AppTest 6 pages sans exception |
| Docs | README recruteur, ENGINEERING_NOTES (14 décisions), vision/ (backlog v2), CI GitHub Actions | ✅ chiffres recalculés sur base courante |

## Décisions clés (détail dans ENGINEERING_NOTES.md)

1. **SQLite/numpy/BM25 plutôt que DuckDB/FAISS/Chroma** : 8k lignes ne justifient pas plus —
   l'anti-sur-ingénierie est un argument d'entretien, pas une paresse.
2. **Agent à 3 niveaux** : Anthropic (si clé) → Ollama hermes3 → **router déterministe** ;
   la démo ne dépend d'AUCUN LLM. Constat live : le function calling de hermes3:3b est
   instable (3 essais) → repli automatique codé dans `react.py`.
3. **`raw_text` exclu de l'extraction de skills** (découverte majeure du build) : les chunks
   `catalogue-raw` sont des pages LISTE contenant les cartes des offres **voisines** —
   « Mistral » était compté comme skill sur 60 offres à cause de la carte employeur Mistral AI
   adjacente. Attribution fiable = `title + snippet` uniquement ; raw_text reste indexé par le
   RAG (rappel). Même correctif appliqué à extract_llm et au golden set.
4. **Anti-hallucination systémique** : NULL si absent (company WTTJ = NULL : le champ n'existe
   pas dans la source !), evidence_span vérifié, couverture salariale affichée à côté de toute
   stat, familles présentées comme weak labels, La Défense non géocodée plutôt qu'imputée.

## Découvertes sur les données (vérifiées, utiles pour les autres projets du portfolio)

- WTTJ `catinfo2.json` n'a **pas de champ company** (seulement le slug d'URL).
- Indeed : **aucun** `remote=true` (5 724 false), jobTypes sans CDI/CDD/Alternance
  (Temps plein/partiel/Stage seulement) → le contrat Indeed est quasi toujours NULL.
- Salaires : 1 686 chaînes Indeed TOUTES parsées (880 an / 411 mois / 254 jour / 90 heure),
  344 WTTJ structurés, 56 rejets aberrants → 1 979 annualisés (le pitch en espérait 1 100-1 400).
- cross-site `byUrl` est asymétrique : 16 jk Indeed pointent vers la même offre WTTJ
  (273 dups Indeed vs 257 twins WTTJ) — cohérent, pas un bug.
- 28 libellés de ville non géocodables par BAN (La Défense 142 offres, Marne-la-Vallée…) :
  quartiers/zones, pas des communes.

## Ce qui reste (roadmap assumée, rien de bloquant)

1. **Relire les 60 annotations du golden set** (assistées par IA, en-tête `_meta`).
2. **Extraction LLM massive** avec une clé Anthropic (`extract_llm --limit N` prêt,
   backend implémenté mais jamais testé live faute de clé) puis `metrics --method llm`.
3. Lexique : ajouter Trino, Celonis, DevOps, GitOps, Composer (7 fn connus du golden).
4. Vérif visuelle des cartes folium dans un navigateur (HTTP 200 et AppTest OK, rendu
   navigateur non inspecté) ; push GitHub pour valider ci.yml et le rendu Mermaid.
5. Module Vision = v2 (vision/README.md) ; brancher le rebuild sur la tâche 6h existante.

## Commandes utiles

```powershell
.venv\Scripts\streamlit.exe run app/ui.py            # UI (6 pages)
.venv\Scripts\uvicorn.exe app.api:app                # API
.venv\Scripts\python.exe -m pytest                   # 184 tests
.venv\Scripts\python.exe -m cartoia.agent.router "salaire data engineer ?"
powershell -File scripts/build_all.ps1               # pipeline complet (~15 min, ré-encode les embeddings)
```

Build orchestré le 2026-06-10 (workflow 10 agents, ~103 min, phases Socle → Modules ×7 →
Intégration → Docs). Données sources locales non versionnées, en lecture seule
(résolution via `CARTOIA_SOURCES_DIR` / `data/sources_dir.txt`, cf. `src/cartoia/config.py`).

## Publication GitHub (notes du 2026-06-10, soir)

- Depersonnalisation faite : aucun nom, e-mail, chemin personnel ni ville-domicile dans le
  code, les docs, le golden set NI dans l historique git (reecrit en 9 commits, audite par
  git grep sur tous les objets). Seule exception legitime : les communes Le Bourget /
  Le Bourget-du-Lac dans data/reference/communes_geo.json (donnees parmi 336 communes).
- Auteur des commits : cartoia <cartoia@users.noreply.github.com> (neutre). Pour re-attribuer
  les commits a ton compte GitHub plus tard :
  git config user.name "TonPseudo"
  git config user.email "TonPseudo@users.noreply.github.com"
  git rebase --root --exec "git commit --amend --no-edit --reset-author"
- Chemin des donnees sources : non versionne — resolu par config.py via CARTOIA_SOURCES_DIR
  ou data/sources_dir.txt (gitignore) ou data/raw/. Point de reference des distances :
  CARTOIA_REF_CITY / CARTOIA_REF_LAT / CARTOIA_REF_LON (defaut : centre de Paris).
