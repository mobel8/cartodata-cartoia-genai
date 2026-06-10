# Module Vision — backlog v2 (non implémenté, volontairement)

> Statut : **stub honnête**. Rien dans ce dossier ne tourne. Ce document existe pour que le
> périmètre soit explicite : ce qui est livré en v1 est livré et mesuré ; ceci ne l'est pas.

## Objectif visé

Croiser une lecture **visuelle** du territoire avec les données marché de CartoIA :

- classifier en zero-shot (CLIP ou équivalent open-source) des vues du bâti autour d'une
  zone d'étude IDF configurable (REF_POINT de `config.py`) — typologie simple :
  pavillonnaire / petit collectif / grand ensemble / zone d'activité / friche ;
- croiser ces classes avec les transactions DVF (valeurs foncières open data) et la densité
  d'offres data/IA géocodées (table `communes` de CartoIA) ;
- produire une carte « où vivre / où postuler » : prix au m², typologie du bâti, distance
  vers l'emploi depuis le point de référence configurable (REF_POINT de `config.py`).

## Pourquoi c'est reporté (v1)

1. **Périmètre** : la v1 devait prouver le cœur — ingestion fiable, agent multi-outils,
   RAG, extraction mesurée par evidence. Un module Vision bâclé aurait affaibli l'ensemble.
2. **Pas de GPU local** : l'inférence CLIP sur des milliers de tuiles en CPU est trop lente
   pour itérer sérieusement (le simple encodage des 7 923 offres en MiniLM a pris ~11 min).
3. **Anti-hallucination** : la règle du projet impose des sorties vérifiables. Pour la
   vision, cela demande un protocole d'évaluation (échantillon annoté main, matrice de
   confusion) qui n'existe pas encore — le construire fait partie du plan, pas l'éluder.

## Plan d'attaque (quand le module sera ouvert)

1. **Données** : tuiles aériennes IGN (BD ORTHO / Géoportail, licence ouverte) sur un
   carré de ~10 km autour de la zone d'étude IDF configurable (REF_POINT de `config.py`) ;
   transactions DVF filtrées sur les mêmes communes.
2. **Baseline zero-shot** : CLIP multilingue, prompts FR/EN par classe, sur ~200 tuiles ;
   annotation manuelle de ces 200 tuiles → précision/rappel par classe AVANT toute carte.
3. **Seuil d'acceptation** : pas de publication de carte si la précision macro < 0.8 ;
   sinon, on publie la matrice de confusion à côté de la carte (même contrat d'honnêteté
   que la page « Qualité & méthode » de l'UI).
4. **Intégration** : nouvelle table `vision_tiles` (tile_id, lat, lon, classe, score),
   jointure avec `communes`, page Streamlit dédiée, et un 5e outil d'agent uniquement si
   les métriques le justifient.
