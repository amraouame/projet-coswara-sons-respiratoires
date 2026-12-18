"""Étape 9 : approche par détection d'anomalies (apprentissage sur la seule classe COVID−).
Idée : si les sons COVID+ s'écartent d'une « normalité » apprise sur les négatifs, un détecteur
non supervisé entraîné uniquement sur des COVID− devrait leur attribuer un score d'anomalie élevé.
Détecteurs : Isolation Forest, Local Outlier Factor (mode novelty), après standardisation + ACP 95 %.
Protocole : StratifiedGroupKFold 5 plis sur le TRAIN ; dans chaque pli, le détecteur est ajusté sur
les COVID− du pli d'entraînement, puis on mesure l'AUC du score d'anomalie sur le pli de validation.
Sortie : <work>/anomaly_<model>.csv
Usage : python 09_anomaly.py --work work --coswara data/coswara --model beats
"""
import argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from common import MODALITIES, load_metadata

warnings.filterwarnings("ignore")


def detectors():
    return {
        "IsolationForest": lambda: make_pipeline(StandardScaler(), PCA(0.95, random_state=0),
                                                 IsolationForest(n_estimators=300, random_state=0)),
        "LOF": lambda: make_pipeline(StandardScaler(), PCA(0.95, random_state=0),
                                     LocalOutlierFactor(n_neighbors=20, novelty=True)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--coswara", required=True)
    ap.add_argument("--model", default="mfcc")
    a = ap.parse_args()
    work = Path(a.work)
    meta = load_metadata(a.coswara)
    split = pd.read_csv(work / "split.csv").set_index("id").split
    emb = pd.read_parquet(work / f"emb_{a.model}.parquet")
    rows = []
    for mod in MODALITIES:
        E = emb.xs(mod, level="modality")
        E = E[E.index.isin(split.index)]
        E = E[split.loc[E.index].values == "train"]
        X, y, g = E.values.astype(np.float32), meta.loc[E.index, "covid"].values, np.asarray(E.index)
        for name, make in detectors().items():
            aucs = []
            for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
                d = make().fit(X[tr][y[tr] == 0])
                aucs.append(roc_auc_score(y[va], -d.score_samples(X[va])))  # score élevé = plus anormal
            rows.append(dict(embedding=a.model, modality=mod, detector=name,
                             AUC=np.mean(aucs), AUC_sd=np.std(aucs, ddof=1)))
            print(a.model, mod, name, f"AUC={np.mean(aucs):.3f}±{np.std(aucs, ddof=1):.3f}", flush=True)
    pd.DataFrame(rows).to_csv(work / f"anomaly_{a.model}.csv", index=False)


if __name__ == "__main__":
    main()
