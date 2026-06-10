# ENGINEERING_NOTES — décisions d'architecture, déviations, arbitrages

> Conformément à SPEC.md : toute déviation par rapport au contrat technique est justifiée ici.
> Format : décision → alternatives écartées → pourquoi → limite assumée.
> Tous les chiffres cités sont observés (base du 2026-06-10), aucun n'est estimé.

---

## 1. SQLite stdlib plutôt que DuckDB / PostgreSQL / Spark

**Décision** : une seule base `data/cartoia.db` en SQLite, accédée via `sqlite3` de la stdlib
(`Row` factory, DDL centralisé dans `src/cartoia/db.py`).

**Pourquoi** : le dataset fait 7 923 lignes. Tout moteur distribué ou colonnaire serait de la
sur-ingénierie pure : SQLite tient le dataset entier en cache, répond en millisecondes aux
agrégats de l'UI, ne demande aucun serveur, et le fichier unique se copie/supprime/rebuild
trivialement. Zéro dépendance, zéro configuration, et le schéma est lisible par n'importe qui.

**Limite** : pas de concurrence en écriture (sans objet ici : l'API et l'UI sont read-only,
seul le pipeline écrit) ; au-delà de quelques millions de lignes, DuckDB deviendrait pertinent
pour les agrégats analytiques.

## 2. RAG : rank-bm25 + cosinus numpy plutôt que FAISS / Chroma / Elasticsearch

**Décision** : index BM25 picklé (`bm25.pkl`, 2.5 Mo) + matrice d'embeddings optionnelle
(`embeddings.npy`, 7923×384 float32 L2-normalisée, 12 Mo), fusion RRF (k=60), dédup twins
au moment de la recherche.

**Pourquoi** : à 7 923 documents, le produit scalaire numpy calcule TOUS les cosinus en
quelques millisecondes — une base vectorielle n'apporterait que de la complexité
opérationnelle (serveur, persistance, version d'index). La couche dense est **optionnelle**
(`sentence-transformers` dans `requirements-embeddings.txt`) : sans elle, BM25 seul, avec
dégradation propre testée. L'encodage CPU du corpus a pris 679 s, fait une fois au build.

**Limite** : recherche en mémoire, rechargée par process ; pas d'ANN — inutile à cette
échelle, à reconsidérer au-delà de ~10⁵ documents.

## 3. Dédup cross-site : golden record WTTJ

**Décision** : pour chaque paire WTTJ↔Indeed détectée (`cross-site.json`, 530 entrées),
l'offre **Indeed** est marquée `is_twin_dup=1` (273 offres) et les deux reçoivent `twin_url`.
Tout agrégat (UI, API, outils de l'agent, prompt système) exclut `is_twin_dup=1`.

**Pourquoi** : l'offre WTTJ est structurellement plus riche (contrat canon, profession_fr,
exp/edu, salaire structuré, date exacte) : c'est la golden record naturelle. Marquer plutôt
que supprimer garde la traçabilité (l'offre Indeed reste consultable, le RAG la dédoublonne
à la recherche).

**Limite** : la détection des paires vient du pipeline de scraping amont (similarité
org+titre) ; les paires non détectées restent comptées deux fois (~3.4 % de doublons
détectés, le résiduel n'est pas mesurable sans annotation).

## 4. Salaires : annualisation à hypothèses documentées + bornes de rejet

**Décision** : tout salaire est annualisé avec des facteurs **explicites et figés dans
`config.py`** : mensuel ×12, journalier ×218 (jours ouvrés facturables), horaire ×1820
(35 h × 52), hebdomadaire ×52. Garde-fous : `sal_mid_annual` < 3 000 € ou > 400 000 €/an →
`sal_parse_method='rejected'`, valeurs NULL (56 offres rejetées : 5 WTTJ + 51 Indeed).
Les bas salaires d'alternance/stage (ex. 5 900 €/an) sont **conservés** : légitimes.

**Pourquoi** : comparer un TJM freelance et un salaire annuel CDI impose une convention ;
plutôt que de la cacher, elle est documentée, testée, et affichée dans l'UI. Les bornes de
rejet éliminent les aberrations de parsing (ex. « 1 € par heure ») sans jamais corriger une
valeur à la main.

**Limite** : ×218 et ×1820 sont des conventions de place, pas des vérités ; le `sal_raw`
source est toujours conservé pour audit.

## 5. Dates : `scan_date` = mtime du fichier, `floor30` exclu des axes temporels

**Décision** : les dates Indeed sont 100 % relatives (« il y a N jours »). Référence =
mtime du fichier `indeed-catinfo.json` (2026-06-09), stockée en meta. « il y a 30+ jours »
→ `date_posted = scan_date − 30` avec `date_precision='floor30'` : c'est une **borne
basse**, donc ces 3 635 offres sont exclues de tout graphique temporel.

**Pourquoi** : le mtime est la meilleure approximation disponible de la date de scan sans
métadonnée dédiée — déviation assumée par rapport à un champ de scan explicite (le scraper
amont n'en écrit pas). Marquer la précision (`exact`/`approx`/`floor30`/NULL) permet à chaque
consommateur de choisir son niveau de rigueur au lieu de subir une date fausse.

**Limite** : si le fichier source est copié/touché, le mtime bouge ; le `scan_date` est figé
en meta au build pour neutraliser ce risque ensuite.

## 6. Politique NULL-si-absent (anti-hallucination, règle absolue)

**Décision** : un champ absent de la source reste NULL en base. Les 7 offres WTTJ en
erreur 404 (payload `{url, status}` seul) ont `title=''` (contrainte NOT NULL) et tout le
reste à NULL. Aucune imputation, aucune valeur « plausible », aucun défaut silencieux.

**Pourquoi** : c'est la condition pour que chaque chiffre affiché soit défendable. Le coût
(couvertures partielles : salaire 25.4 %, skills 14.6 % — 1 120 offres hors twins avec au
moins un skill détecté) est affiché plutôt que
masqué — page UI « Qualité & méthode » dédiée, calculée en direct depuis la base.

## 7. Skills : lexique déterministe + evidence ; `raw_text` volontairement exclu

**Décision** : extraction par lexique de 209 skills canoniques (gérant sigles ambigus : R,
SAS, DAX, C, Go durcis par contexte), chaque ligne `skills` portant `evidence` = span exact
du texte source (base courante : 1 949 lignes, 0 evidence NULL ; contrôle d'intégration sur
15 lignes au hasard : 15/15 vrais positifs). Le texte analysé est `title + snippet` ;
**`raw_text` WTTJ est exclu**.

**Pourquoi l'exclusion** (déviation interne documentée) : `raw_text` provient de
`catalogue-raw*.json` = chunks de pages **LISTE** (~400-500 caractères, bruités) ; un chunk
peut contenir les cartes de plusieurs offres, donc attribuer à une offre les skills de sa
voisine. Précision > rappel : sur le jeu doré, précision = 1.000, rappel = 0.854.

**Limite** : les offres WTTJ n'ayant pas de snippet, leurs skills viennent du titre seul
(187 offres WTTJ avec skills contre 989 Indeed sur la base courante). Les faux négatifs
connus du lexique : Trino, Celonis, DevOps, GitOps, Composer (7 fn sur le jeu doré).

## 8. Géocodage BAN : déviation documentée (appel de secours + biais Île-de-France)

**Décision** : géocodage des 336 `city_canon` distincts via l'API BAN avec cache versionné
(`data/reference/communes_geo.json` — relance = 0 appel HTTP). **Déviation par rapport à un
simple appel naïf** : un appel de secours `limit=10` est ajouté, avec un biais de proximité
vers le point de référence (centre IDF, configurable) pour départager les homonymes.

**Pourquoi** : sans ce biais, « Saint-Ouen » se résout en Saint-Ouen (Loir-et-Cher) au lieu
de Saint-Ouen-sur-Seine (93). Rescues vérifiés : Saint-Ouen → 93070 Saint-Ouen-sur-Seine,
Évry → 91228 Évry-Courcouronnes, Corbeil → 91174 Corbeil-Essonnes. Contrôle qualité : la
commune « Paris » géocodée tombe à 0.46 km de `config.REF_POINT` (seuil 5 km, contrôle
rejoué à chaque relance du module, 0 appel HTTP grâce au cache).

**Limite** : 21 villes hors IdF (Lyon, Lille…) et 7 libellés non résolus (La Défense,
Courtaboeuf, Montparnasse… : des quartiers/zones, pas des communes) restent `lat=NULL`.
≈240 offres (dont La Défense : 142) ne sont donc pas cartographiables — choix
anti-hallucination assumé ; une table de correspondance manuelle (La Défense → Puteaux)
serait possible mais introduirait une décision humaine non sourcée.

## 9. Remote Indeed : `oui_non_precise`

**Décision** (SPEC §5.5, figée à l'ingestion) : le booléen `remote` d'Indeed ne distingue
pas télétravail partiel/total. `true` → `remote='oui_non_precise'`, `false`/absent → NULL.
Seul WTTJ alimente le canon `sur_site|occasionnel|partiel|total`.

**Pourquoi** : mapper `true` → `total` (ou `partiel`) serait une invention. Une valeur
honnêtement floue vaut mieux qu'une valeur précise et fausse.

## 10. Constat dataset : les jobTypes Indeed ne contiennent jamais CDI/CDD/Alternance

**Constat vérifié** (directement dans `indeed-catinfo.json`) : le champ `jobTypes` de ce
dataset ne contient que `Temps plein` / `Temps partiel` / `Stage`. Conséquence : les
1 417 CDI de la base viennent **tous** de WTTJ, et `contract` est NULL pour l'essentiel
d'Indeed (5 440 NULL au global). Ce n'est pas un bug du parser (mapping §5.4 implémenté et
testé) : c'est une absence dans la source, traitée comme telle (NULL).

**Conséquence d'usage** : « combien de CDI ? » → 1 417 est exact *sur ce que les sources
déclarent*, et l'agent le formule avec la base de référence explicite.

## 11. Garde-fous `sql_query` de l'agent

**Décision** : l'outil SQL exposé au LLM est en liste blanche stricte : `SELECT` uniquement,
`LIMIT 200` forcé, interdits PRAGMA/ATTACH/INSERT/UPDATE/DELETE/DROP et requêtes multiples
(`;`). Vérifié par tests d'injection (6 patterns refusés, sous-requêtes et apostrophes
échappées acceptées).

**Pourquoi** : un LLM est un utilisateur non fiable par construction. La base est read-only
côté API/UI, mais l'outil lui-même doit être sûr indépendamment du contexte d'appel —
défense en profondeur, et démonstration facile en entretien.

## 12. `evidence_span` comme métrique d'hallucination

**Décision** : l'extraction LLM (`enrich.extract_llm`, sortie Pydantic) n'insère un skill
que si son `evidence_span` est retrouvé **à l'identique** dans le texte source de l'offre.
Le taux de spans rejetés EST le taux d'hallucination mesuré — pas une impression, un nombre.

**Pourquoi** : c'est le même contrat que le lexique (chaque ligne `skills` a une evidence),
donc les deux méthodes sont comparables sur le même jeu doré (60 offres annotées main,
`evals.metrics --method lexicon|llm`).

**État honnête** : seul un run de démonstration a tourné (1 offre, 1 span vérifié,
0 hallucination — échantillon non significatif). Le run massif attend une clé API ou un
modèle local plus rapide ; la note « exactitude salaire 60/60 » de la méthode lexicon est
tautologique (même parseur que l'ingestion) et signalée comme telle dans le rapport d'éval.

## 13. Backend LLM à 3 niveaux ; le fallback déterministe garantit la démo

**Décision** : `get_backend()` auto-détecte : `ANTHROPIC_API_KEY` → Anthropic (tool use
natif) ; sinon Ollama local ; sinon `none` → **router déterministe** (`agent/router.py` :
regex d'intentions FR → mêmes 4 outils → même format de réponse `{answer, steps, sources}`).

**Pourquoi** : une démo qui dépend d'une clé API ou d'un GPU est une démo qui meurt en
entretien. Le router couvre les intentions cœur (comptages, salaires, top skills, proximité
géo, recherche) sans aucun LLM, avec les mêmes garde-fous et la même traçabilité des steps.

**Retour d'expérience mesuré** : hermes3:3b (Ollama, CPU) s'est révélé **non fiable en
function calling** — constaté 3 fois : appels d'outils émis en JSON dans le texte au lieu du
champ natif, parfois corrompus. Deux mitigations dans `react.py` :
`_parse_textual_tool_call` (récupération stricte d'un appel JSON valide) et
`_looks_like_garbled_tool_call` (détection d'un appel irrécupérable → repli automatique sur
le router plutôt qu'afficher du bruit à l'utilisateur). hermes3:8b dépasse le timeout de
300 s sur cette machine (~2 tok/s CPU). Le backend Anthropic est implémenté et testé
unitairement (conversion de messages/blocs tool_use), mais jamais exercé en live : aucune
clé sur la machine de dev — dit tel quel.

## 14. Volontairement reporté (et pourquoi)

- **Module Vision** (CLIP zero-shot sur le bâti × DVF) : hors périmètre v1 — aucun GPU
  local, et le cœur démontrable (agent + RAG + extraction mesurée) devait être irréprochable
  avant d'ouvrir un second front. Backlog documenté dans `vision/README.md`.
- **Fine-tuning** d'un modèle d'extraction : injustifiable avant d'avoir épuisé
  lexique (précision 1.0) + LLM génératif avec vérification d'evidence ; un fine-tuning
  exigerait un jeu annoté bien plus grand que 60 offres.
- **Extraction LLM massive** : commande prête (`python -m cartoia.enrich.extract_llm
  --limit N`), bloquée par le CPU local ; à lancer avec une clé API.
- **Correspondance manuelle des quartiers** (La Défense → Puteaux…) : possible, mais chaque
  entrée serait une décision humaine non sourcée ; reporté tant que le besoin cartographique
  ne le justifie pas explicitement.
