"""Étape 8 : recherche d'hyperparamètres par validation croisée IMBRIQUÉE, groupée par participant.
Boucle externe : StratifiedGroupKFold 5 plis (estimation de la performance).
Boucle interne : GridSearchCV avec StratifiedGroupKFold 3 plis (choix des hyperparamètres),
ajustée uniquement sur le pli d'entraînement externe. Le test n'est pas utilisé.
But : vérifier que les hyperparamètres fixés à la main dans 04 ne biaisent pas la comparaison.
Sortie : <work>/nested_<model>.csv
Usage : python 08_nested_cv.py --work work --coswara data/coswara --model beats
"""
import argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier
from common import load_metadata

warnings.filterwarnings("ignore")


def grids(d):
    return {
        "LogReg": (Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))]),
                   {"clf__C": [0.001, 0.01, 0.1, 1]}),
        "SVM": (Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", class_weight="balanced"))]),
                {"clf__C": [0.3, 1, 3, 10], "clf__gamma": [0.3 / d, 1 / d, 3 / d]}),
        "LightGBM": (LGBMClassifier(n_estimators=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                                    class_weight="balanced", verbose=-1, random_state=0, n_jobs=1),
                     {"num_leaves": [7, 15, 31], "learning_rate": [0.01, 0.03, 0.1]}),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--coswara", required=True)
    ap.add_argument("--model", default="mfcc")
    ap.add_argument("--modalities", nargs="+", default=["cough-heavy", "breathing-deep"])
    a = ap.parse_args()
    work = Path(a.work)
    meta = load_metadata(a.coswara)
    split = pd.read_csv(work / "split.csv").set_index("id").split
    emb = pd.read_parquet(work / f"emb_{a.model}.parquet")
    rows = []
    for mod in a.modalities:
        E = emb.xs(mod, level="modality")
        E = E[E.index.isin(split.index) & (split.reindex(E.index).values == "train")]
        X, y, g = E.values.astype(np.float32), meta.loc[E.index, "covid"].values, np.asarray(E.index)
        for name, (est, grid) in grids(X.shape[1]).items():
            outer = StratifiedGroupKFold(5, shuffle=True, random_state=0)
            aucs, chosen = [], []
            for tr, va in outer.split(X, y, g):
                gs = GridSearchCV(est, grid, scoring="roc_auc", n_jobs=4,
                                  cv=StratifiedGroupKFold(3, shuffle=True, random_state=1))
                gs.fit(X[tr], y[tr], groups=g[tr])
                s = gs.decision_function(X[va]) if hasattr(gs.best_estimator_, "decision_function") else gs.predict_proba(X[va])[:, 1]
                aucs.append(roc_auc_score(y[va], s)); chosen.append(str(gs.best_params_))
            rows.append(dict(embedding=a.model, modality=mod, classifier=name, nested_AUC=np.mean(aucs),
                             nested_AUC_sd=np.std(aucs, ddof=1), params_choisis=" | ".join(chosen)))
            print(a.model, mod, name, f"AUC imbriquée={np.mean(aucs):.3f}±{np.std(aucs, ddof=1):.3f}", flush=True)
    pd.DataFrame(rows).to_csv(work / f"nested_{a.model}.csv", index=False)


if __name__ == "__main__":
    main()
