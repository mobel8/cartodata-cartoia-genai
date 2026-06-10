"""Interface Streamlit CartoIA (streamlit run app/ui.py).

6 pages : Vue marché, Salaires, Compétences, Chat CartoIA, Où je me situe,
Qualité & méthode. Tous les agrégats excluent is_twin_dup=1 (SPEC §6) ; toute
stat salaire affiche n et couverture. Les modules annexes (rag, agent, matching)
sont importés paresseusement : l'app dégrade proprement s'ils manquent.
"""
from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from cartoia.config import DB_PATH, REF_CITY, REF_POINT
from cartoia.db import get_conn

st.set_page_config(page_title="CartoIA", layout="wide")

FAMILIES = ["DS_ML", "IA_GEN", "DATA_ENG", "BI", "DATA_PRODUCT", "AUTRE"]
SAL_OK = ("wttj_struct", "indeed_regex")  # méthodes de parsing exploitables
MIN_GROUP_N = 15  # taille minimale d'un groupe pour les box plots


# ---------------------------------------------------------------------------
# Accès données
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def q(sql: str, params: tuple = ()) -> pd.DataFrame:
    """Exécute une requête SELECT et retourne un DataFrame (cache Streamlit)."""
    conn = get_conn()
    try:
        return pd.read_sql_query(sql, conn, params=list(params))
    finally:
        conn.close()


def scalar(sql: str, params: tuple = ()) -> Any:
    """Première valeur de la première ligne."""
    df = q(sql, params)
    return df.iloc[0, 0] if not df.empty else None


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance haversine en km (rayon terrestre 6371 km)."""
    rl1, rl2 = math.radians(lat1), math.radians(lat2)
    dlat, dlon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(rl1) * math.cos(rl2) * math.sin(dlon / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def render_folium_map(build_fn, key: str) -> None:
    """Affiche une carte folium si folium/streamlit_folium sont installés."""
    try:
        import folium  # noqa: F401 — import paresseux
        from streamlit_folium import st_folium
    except ImportError as exc:
        st.warning(f"Carte indisponible (folium/streamlit-folium manquant) : {exc}")
        return
    st_folium(build_fn(), height=480, use_container_width=True,
              returned_objects=[], key=key)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_marche() -> None:
    st.title("Vue marché — Data/IA en Île-de-France")

    n_total_raw = scalar("SELECT COUNT(*) FROM offers")
    n_twins = scalar("SELECT COUNT(*) FROM offers WHERE is_twin_dup = 1")
    n = scalar("SELECT COUNT(*) FROM offers WHERE is_twin_dup = 0")
    n_wttj = scalar("SELECT COUNT(*) FROM offers WHERE is_twin_dup = 0 AND source = 'wttj'")
    n_indeed = scalar("SELECT COUNT(*) FROM offers WHERE is_twin_dup = 0 AND source = 'indeed'")
    n_companies = scalar(
        "SELECT COUNT(DISTINCT company) FROM offers WHERE is_twin_dup = 0 AND company IS NOT NULL"
    )
    dates = q(
        "SELECT MIN(date_posted) AS dmin, MAX(date_posted) AS dmax "
        "FROM offers WHERE date_precision = 'exact'"
    )
    dmin, dmax = dates.iloc[0]["dmin"], dates.iloc[0]["dmax"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Offres (hors doublons)", f"{n:,}".replace(",", " "))
    c2.metric("WTTJ / Indeed", f"{n_wttj:,} / {n_indeed:,}".replace(",", " "))
    c3.metric("Twins dédupliqués", f"{n_twins} ({100 * n_twins / n_total_raw:.1f} %)")
    c4.metric("Entreprises", f"{n_companies:,}".replace(",", " "))
    c5.metric("Période (dates exactes)", f"{dmin} → {dmax}")
    st.caption(
        "Doublons cross-site (twins) : l'offre Indeed jumelle d'une offre WTTJ est "
        "exclue de tous les agrégats. Période = bornes des dates WTTJ (precision='exact')."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Contrats")
        dfc = q(
            "SELECT COALESCE(contract, 'Non précisé') AS contrat, COUNT(*) AS n "
            "FROM offers WHERE is_twin_dup = 0 GROUP BY contrat ORDER BY n DESC"
        )
        st.plotly_chart(px.bar(dfc, x="contrat", y="n"), width="stretch")
        st.caption("'Non précisé' = jobTypes Indeed absent ou Temps plein/partiel seuls (SPEC §5.4).")
    with col_b:
        st.subheader("Top 15 entreprises")
        dfe = q(
            "SELECT company, COUNT(*) AS n FROM offers "
            "WHERE is_twin_dup = 0 AND company IS NOT NULL "
            "GROUP BY company ORDER BY n DESC LIMIT 15"
        )
        fig = px.bar(dfe.sort_values("n"), x="n", y="company", orientation="h")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Répartition par famille de métier")
    dff = q(
        "SELECT family, COUNT(*) AS n FROM offers WHERE is_twin_dup = 0 "
        "GROUP BY family ORDER BY n DESC"
    )
    st.plotly_chart(px.bar(dff, x="family", y="n"), width="stretch")
    st.caption(
        "Familles = **weak labels** (regex sur le titre, SPEC §5.7) — pas une vérité "
        "terrain. La taxonomie propre du site est `profession_fr` (WTTJ uniquement)."
    )

    st.subheader("Carte des communes (offres géocodées)")
    dfm = q(
        "SELECT o.city_canon, COUNT(*) AS n, c.lat, c.lon "
        "FROM offers o JOIN communes c ON c.city_canon = o.city_canon "
        "WHERE o.is_twin_dup = 0 AND c.lat IS NOT NULL "
        "GROUP BY o.city_canon"
    )
    if dfm.empty:
        st.warning("Aucune commune géocodée : lancer python -m cartoia.enrich.geocode")
        return

    def build_map():
        import folium

        m = folium.Map(location=REF_POINT, zoom_start=10, tiles="cartodbpositron")
        n_max = dfm["n"].max()
        for _, r in dfm.iterrows():
            folium.CircleMarker(
                location=(r["lat"], r["lon"]),
                radius=3 + 22 * math.sqrt(r["n"] / n_max),
                tooltip=f"{r['city_canon']} : {r['n']} offres",
                color="#1f77b4", fill=True, fill_opacity=0.45, weight=1,
            ).add_to(m)
        folium.Marker(
            REF_POINT, tooltip=f"{REF_CITY} (point de référence)",
            icon=folium.Icon(color="red", icon="home"),
        ).add_to(m)
        return m

    render_folium_map(build_map, key="map_marche")
    st.caption(f"{len(dfm)} communes géocodées (BAN) — rayon ∝ √(nb d'offres). Point de référence en rouge.")


def page_salaires() -> None:
    st.title("Salaires annualisés")

    n_total = scalar("SELECT COUNT(*) FROM offers WHERE is_twin_dup = 0")
    df = q(
        "SELECT family, contract, source, sal_mid_annual FROM offers "
        "WHERE is_twin_dup = 0 AND sal_mid_annual IS NOT NULL "
        "AND sal_parse_method IN (?, ?)",
        SAL_OK,
    )
    n_sal = len(df)
    st.info(
        f"**Couverture salariale : {n_sal} offres avec salaire annualisé "
        f"/ {n_total} offres au total = {100 * n_sal / n_total:.1f} %.** "
        "Toutes les statistiques ci-dessous portent UNIQUEMENT sur ces offres : "
        "fort biais de sélection (les offres qui affichent un salaire ne sont pas "
        "représentatives du marché entier)."
    )
    st.caption(
        "Annualisation : mensuel ×12, journalier ×218, horaire ×1820, hebdo ×52 (SPEC §5.2). "
        "Valeurs aberrantes (<3 000 € ou >400 000 €/an) rejetées."
    )

    st.subheader(f"Par famille (groupes avec n ≥ {MIN_GROUP_N})")
    counts_f = df.groupby("family").size()
    keep_f = counts_f[counts_f >= MIN_GROUP_N].index.tolist()
    df_f = df[df["family"].isin(keep_f)]
    if df_f.empty:
        st.warning(f"Aucune famille avec au moins {MIN_GROUP_N} salaires.")
    else:
        fig = px.box(df_f, x="family", y="sal_mid_annual", points="outliers")
        fig.update_yaxes(title="€ / an (mid)")
        st.plotly_chart(fig, width="stretch")
        st.caption("n par famille : " + ", ".join(f"{f}={counts_f[f]}" for f in keep_f))

    st.subheader(f"Par contrat (groupes avec n ≥ {MIN_GROUP_N})")
    dfc = df.copy()
    dfc["contract"] = dfc["contract"].fillna("Non précisé")
    counts_c = dfc.groupby("contract").size()
    keep_c = counts_c[counts_c >= MIN_GROUP_N].index.tolist()
    df_c = dfc[dfc["contract"].isin(keep_c)]
    if df_c.empty:
        st.warning(f"Aucun contrat avec au moins {MIN_GROUP_N} salaires.")
    else:
        fig = px.box(df_c, x="contract", y="sal_mid_annual", points="outliers")
        fig.update_yaxes(title="€ / an (mid)")
        st.plotly_chart(fig, width="stretch")
        st.caption("n par contrat : " + ", ".join(f"{c}={counts_c[c]}" for c in keep_c))

    st.subheader("Distribution")
    fig = px.histogram(df, x="sal_mid_annual", nbins=60, color="source")
    fig.update_xaxes(title="€ / an (mid)")
    st.plotly_chart(fig, width="stretch")
    st.caption(f"n = {n_sal} salaires annualisés (sal_mid_annual), par source.")


def page_competences() -> None:
    st.title("Compétences demandées")
    st.caption(
        "Source : table `skills`, **method='lexicon'** — extraction déterministe par "
        "lexique (~150 skills canoniques) avec *evidence* = span exact du texte source. "
        "Aucun skill inventé : seuls les textes disponibles (snippet Indeed, raw_text WTTJ) "
        "sont scannés."
    )

    n_skill_offers = scalar(
        "SELECT COUNT(DISTINCT s.offer_id) FROM skills s "
        "JOIN offers o ON o.id = s.offer_id WHERE s.method = 'lexicon' AND o.is_twin_dup = 0"
    )
    n_total = scalar("SELECT COUNT(*) FROM offers WHERE is_twin_dup = 0")
    st.info(
        f"{n_skill_offers} offres (hors twins) ont au moins un skill détecté "
        f"sur {n_total} ({100 * (n_skill_offers or 0) / n_total:.1f} %) — beaucoup d'offres "
        "n'ont pas de texte exploitable (pas de snippet / raw_text)."
    )

    st.subheader("Top 25 global")
    df = q(
        "SELECT s.skill, COUNT(DISTINCT s.offer_id) AS n FROM skills s "
        "JOIN offers o ON o.id = s.offer_id "
        "WHERE s.method = 'lexicon' AND o.is_twin_dup = 0 "
        "GROUP BY s.skill ORDER BY n DESC LIMIT 25"
    )
    if df.empty:
        st.warning("Table skills vide : lancer python -m cartoia.enrich.skills_lexicon")
        return
    st.plotly_chart(
        px.bar(df.sort_values("n"), x="n", y="skill", orientation="h", height=650),
        width="stretch",
    )

    st.subheader("Top 25 par famille")
    fam = st.selectbox("Famille", FAMILIES, index=0)
    dff = q(
        "SELECT s.skill, COUNT(DISTINCT s.offer_id) AS n FROM skills s "
        "JOIN offers o ON o.id = s.offer_id "
        "WHERE s.method = 'lexicon' AND o.is_twin_dup = 0 AND o.family = ? "
        "GROUP BY s.skill ORDER BY n DESC LIMIT 25",
        (fam,),
    )
    if dff.empty:
        st.warning(f"Aucun skill détecté pour la famille {fam}.")
    else:
        st.plotly_chart(
            px.bar(dff.sort_values("n"), x="n", y="skill", orientation="h", height=650),
            width="stretch",
        )
    st.caption("Famille = weak label (regex titre) — voir page Qualité & méthode.")


def _detect_backend() -> str:
    """Nom du backend LLM actif ('router' si aucun LLM)."""
    try:
        from cartoia.agent.llm import get_backend  # import paresseux

        name = get_backend().name
        return "router" if name == "none" else name
    except ImportError:
        return "router"
    except Exception as exc:  # noqa: BLE001 — informatif seulement
        return f"indéterminé ({exc})"


def _ask_agent(question: str) -> tuple[dict | None, str | None]:
    """Appelle react.ask, fallback router. Retourne (résultat, message d'erreur)."""
    try:
        from cartoia.agent.react import ask  # import paresseux

        return ask(question), None
    except ImportError as exc:
        try:
            from cartoia.agent.router import answer

            return answer(question), f"module react indisponible ({exc}) — router déterministe utilisé"
        except ImportError as exc2:
            return None, f"Agent indisponible : {exc2}"
    except Exception as exc:  # noqa: BLE001 — l'UI ne doit jamais crasher
        return None, f"Erreur agent : {exc}"


def _render_assistant_msg(msg: dict) -> None:
    st.markdown(msg["content"])
    steps = msg.get("steps") or []
    if steps:
        with st.expander(f"Étapes & outils ({len(steps)})"):
            for i, s in enumerate(steps, 1):
                ok = "✓" if s.get("ok") else "✗"
                st.markdown(f"`{i}. {ok} {s.get('tool', '?')}` — arguments : `{json.dumps(s.get('arguments', {}), ensure_ascii=False)}`")
    sources = msg.get("sources") or []
    if sources:
        st.markdown("**Sources :** " + " · ".join(f"[{i}]({u})" for i, u in enumerate(sources, 1)))


def page_chat() -> None:
    st.title("Chat CartoIA")

    if "backend_name" not in st.session_state:
        st.session_state.backend_name = _detect_backend()
    backend = st.session_state.backend_name
    st.caption(f"Backend actif : **{backend}**")
    if backend == "ollama":
        st.warning("Backend Ollama local : réponse lente (CPU local), patience.")
    elif backend == "router":
        st.caption(
            "Aucun LLM détecté : router déterministe (regex → outils SQL/RAG/geo). "
            "Questions comprises : comptages, salaires, top compétences, proximité, recherche."
        )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                _render_assistant_msg(msg)
            else:
                st.markdown(msg["content"])

    prompt = st.chat_input("Ex : quel est le salaire médian d'un data engineer à Paris ?")
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("L'agent réfléchit…"):
                result, err = _ask_agent(prompt)
            if result is None:
                st.warning(err)
                msg = {"role": "assistant", "content": f"_{err}_", "steps": [], "sources": []}
            else:
                if err:
                    st.caption(err)
                msg = {
                    "role": "assistant",
                    "content": result.get("answer", ""),
                    "steps": result.get("steps", []),
                    "sources": result.get("sources", []),
                }
                _render_assistant_msg(msg)
        st.session_state.chat_history.append(msg)


def page_matching() -> None:
    st.title("Où je me situe")
    st.caption(
        "Colle ton profil (texte libre) : skills détectés par lexique, offres les plus "
        "proches (overlap de skills + similarité), skills manquants et position salariale."
    )

    profile = st.text_area(
        "Ton profil",
        height=180,
        placeholder="Ex : Data analyst junior, Python, SQL, Power BI, un peu de dbt et GCP…",
    )
    col1, col2 = st.columns(2)
    fam_choice = col1.selectbox("Famille cible (optionnel)", ["(toutes)"] + FAMILIES)
    k = col2.slider("Nombre d'offres à matcher", 5, 30, 10)

    if st.button("Me positionner", type="primary"):
        if not profile.strip():
            st.warning("Profil vide : colle d'abord un texte.")
        else:
            try:
                from cartoia.matching.match import match_profile  # import paresseux
            except ImportError as exc:
                st.warning(f"Module matching indisponible : {exc}")
            else:
                family = None if fam_choice == "(toutes)" else fam_choice
                try:
                    with st.spinner("Matching en cours…"):
                        st.session_state.match_result = match_profile(profile, k=k, family=family)
                except Exception as exc:  # noqa: BLE001 — l'UI ne doit jamais crasher
                    st.warning(f"Erreur matching : {exc}")

    res = st.session_state.get("match_result")
    if not res:
        return

    skills = res.get("skills_detected") or []
    st.subheader("Skills détectés dans ton profil")
    st.markdown(
        (" · ".join(f"`{s}`" for s in skills) or "_aucun skill du lexique détecté_")
        + f"  — méthode : {res.get('skills_method', '?')}"
    )

    matches = res.get("matches") or []
    st.subheader(f"Top {len(matches)} offres matchées")
    if matches:
        dfm = pd.DataFrame([
            {
                "Titre": m.get("title"),
                "Entreprise": m.get("company"),
                "Ville": m.get("city"),
                "Score": m.get("score"),
                "Jaccard": m.get("jaccard"),
                "Skills communs": ", ".join(m.get("skills_common") or []),
                "Skills manquants": ", ".join(m.get("skills_missing") or []),
                "URL": m.get("url"),
            }
            for m in matches
        ])
        st.dataframe(
            dfm, width="stretch", hide_index=True,
            column_config={"URL": st.column_config.LinkColumn("URL")},
        )

    sal = res.get("salary_position") or {}
    st.subheader("Position salariale")
    if sal.get("note"):
        st.info(sal["note"])
    c1, c2, c3 = st.columns(3)
    med = sal.get("matched_median_annual")
    c1.metric("Médiane offres matchées", f"{med:,} €/an".replace(",", " ") if med else "n/a")
    pct = sal.get("percentile")
    c2.metric(f"Percentile marché {sal.get('market_family') or 'global'}",
              f"P{pct}" if pct is not None else "n/a")
    c3.metric(
        "Couverture salaire (matches / marché)",
        f"{sal.get('matched_with_salary', 0)}/{sal.get('matched_total', 0)} · "
        f"{sal.get('market_n_with_salary', 0)}/{sal.get('market_total', 0)}",
    )

    if matches:
        st.subheader("Carte des matches (distance depuis le point de référence)")
        ids = [int(m["offer_id"]) for m in matches if m.get("offer_id") is not None]
        placeholders = ",".join("?" * len(ids))
        dfg = q(
            "SELECT o.id, o.title, o.city_canon, c.lat, c.lon "
            "FROM offers o JOIN communes c ON c.city_canon = o.city_canon "
            f"WHERE c.lat IS NOT NULL AND o.id IN ({placeholders})",
            tuple(ids),
        )
        if dfg.empty:
            st.caption("Aucun match géocodé (villes absentes de la table communes).")
        else:
            def build_map():
                import folium

                m = folium.Map(location=REF_POINT, zoom_start=10, tiles="cartodbpositron")
                folium.Marker(
                    REF_POINT, tooltip=f"{REF_CITY} (référence)",
                    icon=folium.Icon(color="red", icon="home"),
                ).add_to(m)
                for _, r in dfg.iterrows():
                    km = haversine_km(REF_POINT[0], REF_POINT[1], r["lat"], r["lon"])
                    folium.Marker(
                        (r["lat"], r["lon"]),
                        tooltip=f"{r['title']} — {r['city_canon']} ({km:.1f} km)",
                        icon=folium.Icon(color="blue"),
                    ).add_to(m)
                    folium.PolyLine(
                        [REF_POINT, (r["lat"], r["lon"])],
                        weight=1.5, color="#666", opacity=0.6,
                        tooltip=f"{km:.1f} km",
                    ).add_to(m)
                return m

            render_folium_map(build_map, key="map_match")
            st.caption(f"{len(dfg)}/{len(matches)} matches géocodés (jointure communes/BAN).")


def page_qualite() -> None:
    st.title("Qualité & méthode")
    st.caption("Tous les taux ci-dessous sont calculés EN DIRECT depuis data/cartoia.db.")

    n = scalar("SELECT COUNT(*) FROM offers WHERE is_twin_dup = 0")
    n_raw = scalar("SELECT COUNT(*) FROM offers")

    st.subheader("Complétude par champ (hors doublons twins)")
    fields = {
        "Salaire annualisé (sal_mid_annual)": "sal_mid_annual IS NOT NULL",
        "Salaire brut affiché (sal_raw)": "sal_raw IS NOT NULL AND sal_raw != ''",
        "Expérience (exp_level, WTTJ seul)": "exp_level IS NOT NULL",
        "Éducation (edu_level, WTTJ seul)": "edu_level IS NOT NULL",
        "Date de publication (toutes précisions)": "date_posted IS NOT NULL",
        "Entreprise": "company IS NOT NULL",
        "Ville canonisée": "city_canon IS NOT NULL",
        "Texte (snippet ou raw_text)":
            "(snippet IS NOT NULL AND snippet != '') OR (raw_text IS NOT NULL AND raw_text != '')",
    }
    rows = []
    for label, cond in fields.items():
        c = scalar(f"SELECT COUNT(*) FROM offers WHERE is_twin_dup = 0 AND ({cond})")
        rows.append({"Champ": label, "n": int(c), "Complétude %": round(100 * c / n, 1)})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.subheader("Dates : précision")
    dfd = q(
        "SELECT COALESCE(date_precision, 'NULL') AS precision, COUNT(*) AS n "
        "FROM offers WHERE is_twin_dup = 0 GROUP BY precision ORDER BY n DESC"
    )
    st.dataframe(dfd, width="stretch", hide_index=True)
    st.markdown(
        "- **exact** : date ISO fournie par WTTJ.\n"
        "- **approx** : « il y a N jours » Indeed → date_scan − N (date_scan = mtime du fichier).\n"
        "- **floor30** : « il y a 30+ jours » Indeed → date_scan − 30 = **borne basse** : "
        "l'offre peut être bien plus ancienne. Ces offres sont EXCLUES de tout axe temporel.\n"
        "- **NULL** : offres WTTJ en 404 (aucune donnée)."
    )

    st.subheader("Géocodage des communes")
    n_communes = scalar("SELECT COUNT(*) FROM communes")
    n_geo = scalar("SELECT COUNT(*) FROM communes WHERE lat IS NOT NULL")
    n_city = scalar("SELECT COUNT(*) FROM offers WHERE is_twin_dup = 0 AND city_canon IS NOT NULL")
    n_offers_geo = scalar(
        "SELECT COUNT(*) FROM offers o WHERE o.is_twin_dup = 0 AND o.city_canon IS NOT NULL "
        "AND EXISTS (SELECT 1 FROM communes c WHERE c.city_canon = o.city_canon AND c.lat IS NOT NULL)"
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Communes géocodées (BAN)", f"{n_geo}/{n_communes}")
    c2.metric("Offres avec ville", f"{n_city}/{n}")
    if n_city:
        c3.metric("Offres géocodables", f"{n_offers_geo} ({100 * n_offers_geo / n_city:.1f} % des offres avec ville)")

    st.subheader("Doublons cross-site (twins)")
    n_dup = scalar("SELECT COUNT(*) FROM offers WHERE is_twin_dup = 1")
    n_wttj_twin = scalar(
        "SELECT COUNT(*) FROM offers WHERE source = 'wttj' AND twin_url IS NOT NULL"
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Offres Indeed marquées doublon", f"{n_dup}")
    c2.metric("Offres WTTJ avec jumelle Indeed", f"{n_wttj_twin}")
    c3.metric("Part des doublons", f"{100 * n_dup / n_raw:.1f} % de {n_raw}")
    st.caption(
        "Paire WTTJ↔Indeed détectée (cross-site.json) : l'offre Indeed est marquée "
        "is_twin_dup=1 (la WTTJ, plus riche, est la golden record) et exclue des agrégats."
    )

    st.subheader("Parsing salaire : méthodes")
    dfs = q(
        "SELECT source, COALESCE(sal_parse_method, 'NULL (pas de salaire affiché)') AS methode, "
        "COUNT(*) AS n FROM offers WHERE is_twin_dup = 0 "
        "GROUP BY source, methode ORDER BY source, n DESC"
    )
    st.dataframe(dfs, width="stretch", hide_index=True)
    st.caption(
        "wttj_struct = champs numériques WTTJ (salMin/salMax/salPer) ; indeed_regex = "
        "regex FR sur texte libre ; rejected = annualisation aberrante (<3 000 € ou "
        ">400 000 €/an) → valeurs mises à NULL, jamais corrigées à la main."
    )

    meta = q("SELECT key, value FROM meta")
    with st.expander("Métadonnées du build (table meta)"):
        st.dataframe(meta, width="stretch", hide_index=True)

    st.subheader("Limites assumées")
    st.markdown(
        "- **Familles = weak labels** : regex ordonnées sur le titre, premier match gagne. "
        "Utile pour agréger, faillible offre par offre (la taxonomie propre est "
        "`profession_fr`, WTTJ uniquement).\n"
        "- **Dates Indeed relatives** : « il y a N jours » converti via la date de scan ; "
        "« 30+ jours » est une borne basse (floor30), exclue des axes temporels.\n"
        "- **raw_text WTTJ = chunks de pages liste** (~400-500 caractères, bruités) : "
        "ce ne sont PAS les descriptions complètes des offres.\n"
        "- **Biais de sélection des salaires** : seules ~25 % des offres affichent un "
        "salaire ; les stats salaire ne décrivent que ce sous-ensemble (n et couverture "
        "toujours affichés).\n"
        "- **Anti-hallucination** : tout champ absent reste NULL ; aucun chiffre, skill ou "
        "coordonnée n'est inventé ni imputé."
    )


# ---------------------------------------------------------------------------
# Entrée
# ---------------------------------------------------------------------------
def main() -> None:
    if not DB_PATH.exists():
        st.error(
            f"Base absente : {DB_PATH}\n\n"
            "Lancer d'abord : `python -m cartoia.ingest.build_db` "
            "(puis enrich.skills_lexicon, enrich.geocode, rag.index)."
        )
        st.stop()

    st.sidebar.title("CartoIA")
    st.sidebar.caption("Observatoire du marché Data/IA en Île-de-France")
    page = st.sidebar.radio(
        "Navigation",
        ["Vue marché", "Salaires", "Compétences", "Chat CartoIA", "Où je me situe",
         "Qualité & méthode"],
    )
    pages = {
        "Vue marché": page_marche,
        "Salaires": page_salaires,
        "Compétences": page_competences,
        "Chat CartoIA": page_chat,
        "Où je me situe": page_matching,
        "Qualité & méthode": page_qualite,
    }
    pages[page]()


main()
