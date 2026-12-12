"""Étape 3 : exploration non supervisée des embeddings.
Pour chaque modalité : standardisation -> UMAP (10 d pour le clustering, 2 d pour la figure)
 - HDBSCAN sur l'espace UMAP-10
 - K-means (k choisi par silhouette, 2..8) sur l'espace standardisé réduit par ACP (95 % de variance)
 - Mélange gaussien (k choisi par BIC, covariance diagonale) sur le même espace ACP
Ajusté sur le TRAIN uniquement.
Confrontation aux étiquettes : ARI / NMI vs statut COVID, statut à 3 classes, symptômes,
et vs variables de confusion possibles (sexe, période d'enregistrement).
Usage : python 03_unsupervised.py --work work --coswara data/coswara --model mfcc
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score as ARI, normalized_mutual_info_score as NMI
import umap
from common import MODALITIES, load_metadata

SEED = 0
TARGETS = ["covid", "status3", "any_symptom", "g", "period"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--coswara", required=True)
    ap.add_argument("--model", default="mfcc")
    a = ap.parse_args()
    work = Path(a.work); figd = work / "figures"; figd.mkdir(exist_ok=True)
    meta = load_metadata(a.coswara)
    meta["period"] = np.where(pd.to_datetime(meta.record_date) < "2021-01-01", "2020", "2021")
    emb = pd.read_parquet(work / f"emb_{a.model}.parquet")
    split = pd.read_csv(work / "split.csv")
    train_ids = set(split.id[split.split == "train"])   # le test reste intact
    emb = emb[emb.index.get_level_values("id").isin(train_ids)]
    out = []
    fig, axes = plt.subplots(2, len(MODALITIES), figsize=(4.2 * len(MODALITIES), 8))
    for j, mod in enumerate(MODALITIES):
        E = emb.xs(mod, level="modality")
        E = E[E.index.isin(meta.index)]
        lab = meta.loc[E.index]
        X = StandardScaler().fit_transform(E.values)
        Xp = PCA(n_components=0.95, random_state=SEED).fit_transform(X)
        U10 = umap.UMAP(n_components=10, n_neighbors=30, min_dist=0.0, random_state=SEED).fit_transform(X)
        U2 = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.1, random_state=SEED).fit_transform(X)

        # K-means : k par silhouette
        sil = {k: silhouette_score(Xp, KMeans(k, n_init=10, random_state=SEED).fit_predict(Xp)) for k in range(2, 9)}
        kb = max(sil, key=sil.get)
        km = KMeans(kb, n_init=10, random_state=SEED).fit_predict(Xp)
        # GMM : k par BIC
        bic = {k: GaussianMixture(k, covariance_type="diag", random_state=SEED).fit(Xp).bic(Xp) for k in range(1, 9)}
        kg = min(bic, key=bic.get)
        gm = GaussianMixture(kg, covariance_type="diag", random_state=SEED).fit_predict(Xp)
        # HDBSCAN sur UMAP-10
        hd = HDBSCAN(min_cluster_size=max(15, len(X) // 50), min_samples=5).fit_predict(U10)

        for name, c, space in [("kmeans", km, Xp), ("gmm", gm, Xp), ("umap+hdbscan", hd, U10)]:
            m = c >= 0  # HDBSCAN : -1 = bruit, exclu du silhouette
            ncl = len(set(c[m]))
            row = dict(model=a.model, modality=mod, method=name, n=len(c), k=ncl,
                       noise_frac=float((~m).mean()),
                       silhouette=float(silhouette_score(space[m], c[m])) if ncl > 1 else np.nan)
            for t in TARGETS:
                y = lab[t].astype(str).values
                row[f"ARI_{t}"] = ARI(y, c); row[f"NMI_{t}"] = NMI(y, c)
            out.append(row)

        ax = axes[0, j]
        for v, col in [(0, "#9aa5b1"), (1, "#d1495b")]:
            s = lab.covid.values == v
            ax.scatter(U2[s, 0], U2[s, 1], s=4, c=col, alpha=.6, label="COVID+" if v else "COVID−")
        ax.set_title(f"{mod} — statut COVID"); ax.legend(markerscale=3, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
        ax = axes[1, j]
        ax.scatter(U2[:, 0], U2[:, 1], s=4, c=hd, cmap="tab10", alpha=.7)
        ax.scatter(U2[hd < 0, 0], U2[hd < 0, 1], s=4, c="lightgrey")
        ax.set_title(f"{mod} — clusters HDBSCAN"); ax.set_xticks([]); ax.set_yticks([])
        print(mod, "k-means k=", kb, "GMM k=", kg, "HDBSCAN k=", len(set(hd[hd >= 0])))
    fig.tight_layout(); fig.savefig(figd / f"umap_{a.model}.png", dpi=130)
    res = pd.DataFrame(out)
    res.to_csv(work / f"unsupervised_{a.model}.csv", index=False)
    pd.set_option("display.width", 250)
    print(res[["modality", "method", "k", "noise_frac", "silhouette",
               "ARI_covid", "NMI_covid", "NMI_status3", "NMI_any_symptom", "NMI_g", "NMI_period"]].round(3))


if __name__ == "__main__":
    main()
