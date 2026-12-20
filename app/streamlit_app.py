"""Application Streamlit du projet 10 (Groupe 1) : sons respiratoires Coswara.

Cinq onglets : démo (score COVID-19 d'une toux), participants du test, données, résultats, embeddings.
La chaîne de la démo est celle de l'entraînement : 01_preprocess.process -> 02_embeddings -> modèle (04).
Prototype pédagogique, PAS un dispositif médical.

Lancement, depuis la racine du dépôt :
    streamlit run app/streamlit_app.py                     (Linux / macOS)
    py -m streamlit run app/streamlit_app.py               (Windows, PowerShell)
puis http://localhost:8501
"""
import importlib, io, sys, tempfile
from pathlib import Path

import joblib, numpy as np, pandas as pd, soundfile as sf
import plotly.express as px, plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
SR = 16000
ENC = {"mfcc": "MFCC (référence)", "wav2vec2": "wav2vec 2.0", "clap": "CLAP", "beats": "BEATs"}
MOD = {"cough-heavy": "toux forte", "cough-shallow": "toux légère",
       "breathing-deep": "respiration profonde", "breathing-shallow": "respiration superficielle"}
BLUE, ORANGE, GREEN, GREY = "#2f5ea8", "#e08a2e", "#2e8b57", "#6b7280"
PALETTE = [BLUE, ORANGE, "#2a9d8f", "#7b5ea7", GREEN, GREY]  # couleurs de la présentation
px.defaults.color_discrete_sequence = PALETTE

st.set_page_config(page_title="Coswara · Projet 10", page_icon="🫁", layout="wide")


# ---------------------------------------------------------------- chargements (mis en cache)
@st.cache_resource(show_spinner=False)
def load_bundle(path):
    return joblib.load(path)


@st.cache_resource(show_spinner="Chargement de l'encodeur (téléchargé depuis Hugging Face au premier lancement)…")
def load_encoder(name, beats_ckpt="checkpoints/BEATs_iter3_plus_AS2M.pt"):
    embm = importlib.import_module("02_embeddings")
    return {"mfcc": lambda: embm.mfcc_embed, "wav2vec2": lambda: embm.make_wav2vec2(6), "clap": embm.make_clap,
            "beats": lambda: embm.make_beats(beats_ckpt)}[name]()


@st.cache_data(show_spinner=False)
def load_tables():
    meta = pd.read_csv(ROOT / "donnees" / "metadonnees_participants.csv")
    split = pd.read_csv(ROOT / "donnees" / "split.csv")[["id", "split"]]
    rec = pd.read_csv(ROOT / "donnees" / "recordings.csv")
    sup = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "results").glob("supervised_*_covid.csv"))])
    uns = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "results").glob("unsupervised_*.csv"))])
    return meta.merge(split, on="id"), rec, sup, uns


@st.cache_data(show_spinner=False)
def load_embeddings(name):
    return pd.read_parquet(ROOT / "donnees" / "embeddings" / f"emb_{name}.parquet")


def score(model, X):
    return model.decision_function(X) if hasattr(model, "decision_function") else model.predict_proba(X)[:, 1]


@st.cache_data(show_spinner=False)
def test_scores(bundle_path):
    """Scores du modèle de la démo sur les participants du test, à partir des embeddings sauvegardés."""
    B = load_bundle(bundle_path)
    meta, *_ = load_tables()
    E = load_embeddings(B["embedding"]).xs(B["config"], level="modality")
    t = meta[meta.split == "test"].set_index("id").join(E, how="inner")
    t["score"] = score(B["model"], t[B["columns"]].to_numpy(np.float32))
    return t[["covid", "covid_status", "age", "sexe", "any_symptom", "score"]]


def gauge(s, thr, lo, hi):
    lo, hi = min(lo, s) - 0.1, max(hi, s) + 0.1
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=s, number={"valueformat": ".3f"},
        gauge={"axis": {"range": [lo, hi]}, "bar": {"color": "#1f2937", "thickness": 0.25},
               "steps": [{"range": [lo, thr], "color": "#d9ead3"}, {"range": [thr, hi], "color": "#f6d5b5"}],
               "threshold": {"line": {"color": ORANGE, "width": 4}, "value": thr}}))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=20, b=0))
    return fig


def waveform(y, segs):
    step = max(1, len(y) // 4000)
    t = np.arange(0, len(y), step) / SR
    fig = go.Figure(go.Scatter(x=t, y=y[::step], line=dict(color=GREY, width=1), name="signal"))
    for r in segs:
        fig.add_vrect(x0=r["start"], x1=r["end"], fillcolor=BLUE, opacity=0.18, line_width=0)
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
                      xaxis_title="temps (s)", yaxis_title="amplitude")
    return fig


# ---------------------------------------------------------------- barre latérale
with st.sidebar:
    st.markdown("### 🫁 Projet 10 · Coswara")
    st.caption("Sons respiratoires, embeddings audio et clustering de pathologies")
    st.markdown("**Groupe 1** : Amr Aouame, Khalil Lahouiti, Réda Issami")
    st.divider()
    bundles = sorted({str(p) for p in [ROOT / "models" / "demo.joblib", *(ROOT / "work" / "models").glob("*.joblib")]
                      if Path(p).exists()})
    bpath = st.selectbox("Modèle", bundles, format_func=lambda p: Path(p).name)
    B = load_bundle(bpath)
    st.markdown(f"Encodeur : **{ENC[B['embedding']]}** (gelé)  \n"
                f"Modalité : **{MOD.get(B['config'], B['config'])}**  \n"
                f"Classifieur : `{type(B['model'][-1]).__name__ if hasattr(B['model'], 'steps') else type(B['model']).__name__}`  \n"
                f"Seuil de Youden : **{B['threshold']:.3f}**")
    st.divider()
    st.warning("Prototype pédagogique entraîné sur Coswara. Ce n'est pas un outil de diagnostic.")

meta, rec, sup, uns = load_tables()
st.title("Dépister le COVID-19 dans une toux enregistrée")
st.caption("Corpus ouvert Coswara (IISc Bangalore, CC BY 4.0) · 954 participants · 4 encodeurs gelés · "
           "validation croisée groupée par participant")

tab_demo, tab_test, tab_data, tab_res, tab_emb = st.tabs(
    ["🎙️ Démo", "🧪 Participants du test", "📊 Données", "📈 Résultats", "🧭 Embeddings"])

# ---------------------------------------------------------------- 1. démo
with tab_demo:
    st.subheader(f"Analyser un enregistrement ({MOD.get(B['config'], B['config'])})")
    st.markdown("Même chaîne qu'à l'entraînement : **16 kHz mono → filtre passe-haut 50 Hz → segmentation des épisodes "
                f"→ embedding {ENC[B['embedding']]} → classifieur → seuil de Youden**.")
    c1, c2 = st.columns(2)
    up = c1.file_uploader("Déposer un fichier audio (wav, mp3, ogg, flac, webm)",
                          type=["wav", "mp3", "ogg", "flac", "webm", "m4a"])
    rec_in = c2.audio_input("…ou enregistrer au micro")
    src = up or rec_in
    if src is not None:
        pre = importlib.import_module("01_preprocess")
        with tempfile.TemporaryDirectory() as d:
            raw = Path(d) / ("in" + (Path(getattr(src, "name", "x.wav")).suffix or ".wav"))
            raw.write_bytes(src.getvalue())
            p = Path(d) / "p" / f"{B['config']}.wav"; p.parent.mkdir()  # le nom fixe la segmentation toux/respiration
            try:
                y, sr = sf.read(raw, always_2d=True)
            except Exception:
                import librosa
                y, sr = librosa.load(raw, sr=None, mono=False); y = np.atleast_2d(y).T
            sf.write(p, y.mean(1), sr)
            clean, segs, status = pre.process(str(p))
            import librosa
            full = librosa.load(str(p), sr=SR, mono=True)[0]
        if clean is None:
            st.error(f"Enregistrement inutilisable : {status}.")
        else:
            with st.spinner("Calcul de l'embedding…"):
                x = load_encoder(B["embedding"])(clean)[None, :].astype(np.float32)
            s = float(score(B["model"], x)[0])
            ts = test_scores(bpath)
            r1, r2 = st.columns([1, 1])
            with r1:
                st.plotly_chart(gauge(s, B["threshold"], ts.score.quantile(0.02), ts.score.quantile(0.98)),
                                width="stretch")
                if s >= B["threshold"]:
                    st.error("**Au-dessus du seuil** : profil proche des COVID+ du corpus.")
                else:
                    st.success("**Sous le seuil** : profil proche des négatifs du corpus.")
                pct = (ts.score < s).mean() * 100
                st.caption(f"Score plus élevé que {pct:.0f} % des participants du jeu de test.")
            with r2:
                st.metric("Épisodes détectés", len(segs))
                st.metric(f"Durée utile (sur {len(full) / SR:.1f} s enregistrées)", f"{len(clean) / SR:.1f} s")
                buf = io.BytesIO(); sf.write(buf, clean, SR, format="WAV")
                st.audio(buf.getvalue(), format="audio/wav")
                st.caption("Signal après prétraitement : seuls les épisodes détectés sont gardés.")
            st.plotly_chart(waveform(full, segs), width="stretch")
            st.caption("En bleu : épisodes détectés (librosa.effects.split, fusion < 100 ms, durée minimale).")
    else:
        st.info("Déposez ou enregistrez une toux forte (3 à 5 quintes). Le premier calcul télécharge l'encodeur CLAP "
                "(environ 600 Mo) depuis Hugging Face. Sans réseau, l'onglet *Participants du test* fonctionne "
                "avec les embeddings déjà calculés.")

# ---------------------------------------------------------------- 2. participants du test
with tab_test:
    ts = test_scores(bpath)
    auc = roc_auc_score(ts.covid, ts.score)
    pred = ts.score >= B["threshold"]
    sens, spec = pred[ts.covid == 1].mean(), (~pred[ts.covid == 0]).mean()
    st.subheader("Le modèle sur les participants jamais vus à l'entraînement")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Participants du test ({int(ts.covid.sum())} COVID+)", len(ts))
    m2.metric("AUC test", f"{auc:.3f}")
    m3.metric("Sensibilité", f"{sens:.0%}")
    m4.metric("Spécificité", f"{spec:.0%}")
    g1, g2 = st.columns(2)
    h = ts.assign(statut=np.where(ts.covid == 1, "COVID+", "négatif"))
    fig = px.histogram(h, x="score", color="statut", barmode="overlay", nbins=30, opacity=0.65,
                       color_discrete_map={"COVID+": ORANGE, "négatif": BLUE})
    fig.add_vline(x=B["threshold"], line_dash="dash", line_color="#1f2937", annotation_text="seuil")
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=30, b=10), title="Distribution des scores")
    g1.plotly_chart(fig, width="stretch")
    fpr, tpr, _ = roc_curve(ts.covid, ts.score)
    fig = go.Figure([go.Scatter(x=fpr, y=tpr, line=dict(color=BLUE, width=3), name=f"AUC {auc:.3f}"),
                     go.Scatter(x=[0, 1], y=[0, 1], line=dict(color=GREY, dash="dot"), name="hasard")])
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=30, b=10), title="Courbe ROC (test)",
                      xaxis_title="1 − spécificité", yaxis_title="sensibilité")
    g2.plotly_chart(fig, width="stretch")
    st.markdown("**Tester un participant précis** (score calculé à partir de son embedding sauvegardé)")
    who = st.selectbox("Participant", ts.index, format_func=lambda i: f"{i[:10]}…  ({ts.loc[i, 'covid_status']})")
    r = ts.loc[who]
    k1, k2, k3 = st.columns(3)
    k1.metric("Score", f"{r.score:.3f}", "au-dessus du seuil" if r.score >= B["threshold"] else "sous le seuil",
              delta_color="inverse" if r.score >= B["threshold"] else "normal")
    k2.metric("Vrai statut", "COVID+" if r.covid else "négatif")
    k3.metric("Âge / sexe", f"{r.age:.0f} ans · {r.sexe}")

# ---------------------------------------------------------------- 3. données
with tab_data:
    st.subheader("Le sous-ensemble Coswara utilisé")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Participants", len(meta))
    d2.metric(f"COVID+ ({meta.covid.mean():.0%})", int(meta.covid.sum()))
    d3.metric(f"Enregistrements retenus (sur {len(rec)})", int((rec.status == "ok").sum()))
    d4.metric("Split train / test", f"{(meta.split == 'train').sum()} / {(meta.split == 'test').sum()}")
    e1, e2 = st.columns(2)
    fig = px.histogram(meta.assign(statut=meta.covid.map({1: "COVID+", 0: "négatif"})), x="age", color="statut",
                       nbins=30, barmode="overlay", opacity=0.65, color_discrete_map={"COVID+": ORANGE, "négatif": BLUE})
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), title="Âge selon le statut")
    e1.plotly_chart(fig, width="stretch")
    cs = meta.covid_status.value_counts().rename_axis("statut").reset_index(name="n")
    fig = px.bar(cs, x="n", y="statut", orientation="h", color_discrete_sequence=[BLUE])
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), title="Statuts déclarés", yaxis_title=None)
    e2.plotly_chart(fig, width="stretch")
    q = rec.assign(modalite=rec.modality.map(MOD))
    fig = px.box(q[q.status == "ok"], x="modalite", y="dur_clean", color_discrete_sequence=[GREEN], points=False)
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), title="Durée utile après segmentation (s)",
                      xaxis_title=None, yaxis_title="secondes")
    st.plotly_chart(fig, width="stretch")
    st.caption("Le split train/test est fait par participant, avant tout prétraitement (pas de fuite).")

# ---------------------------------------------------------------- 4. résultats
with tab_res:
    st.subheader("Apprentissage supervisé : AUC en validation croisée groupée")
    s = sup[sup.grouped_cv & sup.config.isin(MOD)].copy()
    s["encodeur"] = s.embedding.map(ENC); s["modalité"] = s.config.map(MOD)
    f1, f2 = st.columns([1, 2])
    mod_sel = f1.selectbox("Modalité", list(MOD), index=0, format_func=MOD.get)
    clf_sel = f2.multiselect("Classifieurs", sorted(s.classifier.unique()),
                             default=["LogReg", "SVM", "PCA+SVM", "LightGBM", "kNN"])
    v = s[(s.config == mod_sel) & s.classifier.isin(clf_sel)]
    fig = px.bar(v, x="encodeur", y="cv_AUC", color="classifier", barmode="group", error_y="cv_AUC_sd",
                 color_discrete_sequence=PALETTE,
                 category_orders={"encodeur": list(ENC.values())})
    fig.add_hline(y=0.5, line_dash="dot", line_color=GREY, annotation_text="hasard (Dummy)")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), yaxis_range=[0.45, 0.85], yaxis_title="AUC (CV)")
    st.plotly_chart(fig, width="stretch")
    best = s[s.classifier != "Dummy"].sort_values("cv_AUC", ascending=False).groupby("embedding").head(1)
    st.markdown("**Meilleur modèle par encodeur**")
    st.dataframe(best[["encodeur", "modalité", "classifier", "cv_AUC", "cv_AUC_sd", "test_AUC",
                       "test_sensitivity", "test_specificity"]].round(3), hide_index=True, width="stretch")
    lk = sup[sup.config == mod_sel].pivot_table(index=["embedding", "classifier"], columns="grouped_cv", values="cv_AUC")
    if lk.shape[1] == 2:
        lk = (lk[False] - lk[True]).groupby(level=0).mean()
        st.markdown(f"**Fuite** : sans regroupement par participant, l'AUC gagne en moyenne "
                    f"{lk.min() * 100:.1f} à {lk.max() * 100:.1f} points (gain illusoire).")
    st.subheader("Non supervisé : les clusters suivent-ils le COVID ?")
    u = uns[uns.modality == mod_sel].assign(encodeur=lambda x: x.model.map(ENC))
    fig = px.bar(u, x="encodeur", y="ARI_covid", color="method", barmode="group",
                 category_orders={"encodeur": list(ENC.values())})
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="ARI avec le statut COVID")
    st.plotly_chart(fig, width="stretch")
    st.caption("ARI proche de 0 : les regroupements naturels des embeddings ne correspondent pas au statut COVID.")

# ---------------------------------------------------------------- 5. embeddings
with tab_emb:
    st.subheader("Explorer les embeddings gelés")
    a1, a2, a3 = st.columns(3)
    enc = a1.selectbox("Encodeur", list(ENC), index=3, format_func=ENC.get)
    mod = a2.selectbox("Modalité ", list(MOD), format_func=MOD.get)
    proj = a3.radio("Projection", ["ACP", "UMAP"], horizontal=True)
    E = load_embeddings(enc).xs(mod, level="modality")
    df = meta.set_index("id").join(E, how="inner")
    df = df[df.split == "train"]  # projection ajustée sur le train seulement
    X = StandardScaler().fit_transform(df[E.columns].to_numpy())
    if proj == "ACP":
        pca = PCA(2, random_state=0).fit(X); Z = pca.transform(X)
        lab = [f"CP{i + 1} ({v:.0%})" for i, v in enumerate(pca.explained_variance_ratio_)]
    else:
        with st.spinner("UMAP…"):
            import umap
            Z = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(PCA(50).fit_transform(X))
        lab = ["UMAP 1", "UMAP 2"]
    color = st.radio("Couleur", ["statut COVID", "sexe", "symptômes", "âge"], horizontal=True)
    col = {"statut COVID": df.covid.map({1: "COVID+", 0: "négatif"}), "sexe": df.sexe,
           "symptômes": df.any_symptom.map({1: "avec", 0: "sans"}), "âge": df.age}[color]
    fig = px.scatter(x=Z[:, 0], y=Z[:, 1], color=col, opacity=0.7, labels={"x": lab[0], "y": lab[1], "color": color},
                     color_discrete_sequence=[BLUE, ORANGE, GREEN, GREY])
    fig.update_traces(marker_size=6)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"{len(df)} participants du train, {E.shape[1]} dimensions réduites à 2. "
               "Les COVID+ ne forment pas de groupe séparé, ce que confirment les ARI proches de 0.")
