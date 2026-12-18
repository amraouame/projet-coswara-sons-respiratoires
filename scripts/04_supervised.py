"""Étape 4 : évaluation supervisée (COVID+ vs COVID−) sur embeddings gelés.
Classifieurs :
 - baselines simples : Dummy (classe a priori, AUC attendue 0,5) et régression logistique L2 ;
 - modèles plus avancés : SVM RBF, SVM RBF après ACP (95 % de variance), LightGBM, kNN.
 - Validation : StratifiedGroupKFold (groupes = participant), 5 plis x 3 répétitions, sur le TRAIN.
   Seuil de décision choisi dans chaque pli d'entraînement (indice de Youden sur des prédictions
   hors-pli internes, elles aussi groupées), puis appliqué au pli de validation.
 - Test final : chaque modèle est réentraîné sur tout le train (seuil choisi par CV interne) et
   évalué une seule fois sur le test tenu à l'écart.
Configurations :
 - une modalité à la fois (1 enregistrement = 1 participant)
 - 'fusion' : concaténation des 4 modalités par participant (participants complets)
 - 'pooled' : les 4 enregistrements de chaque participant comme échantillons distincts,
   avec CV groupée vs CV NON groupée, pour mesurer la fuite (même personne en train et en validation).
Sortie : supervised_<emb>.csv, et models/<emb>_<config>_<clf>.joblib pour la démo.
Usage : python 04_supervised.py --work work --coswara data/coswara --model mfcc
"""
import argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, roc_curve
from lightgbm import LGBMClassifier
from common import MODALITIES, load_metadata

warnings.filterwarnings("ignore")


def models():
    return {
        "Dummy": DummyClassifier(strategy="prior"),
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)),
        "SVM": make_pipeline(StandardScaler(), SVC(C=1, kernel="rbf", class_weight="balanced", probability=False)),
        "PCA+SVM": make_pipeline(StandardScaler(), PCA(n_components=0.95, random_state=0),
                                 SVC(C=1, kernel="rbf", class_weight="balanced")),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                                   class_weight="balanced", verbose=-1, random_state=0, n_jobs=2),
        "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, weights="distance")),
    }


def scores(m, X):
    return m.decision_function(X) if hasattr(m, "decision_function") else m.predict_proba(X)[:, 1]


def fit_with_threshold(mdl, X, y, g, seed=0, grouped=True):
    """Ajuste le modèle et choisit le seuil (Youden) sur des prédictions hors-pli internes."""
    inner = StratifiedGroupKFold(3, shuffle=True, random_state=seed) if grouped else StratifiedKFold(3, shuffle=True, random_state=seed)
    m = models()[mdl]
    meth = "decision_function" if hasattr(m, "decision_function") else "predict_proba"
    s = cross_val_predict(m, X, y, groups=g, cv=inner, method=meth)
    s = s[:, 1] if s.ndim == 2 else s
    fpr, tpr, thr = roc_curve(y, s)
    m.fit(X, y)
    return m, thr[np.argmax(tpr - fpr)]


def metrics(y, s, thr):
    p = (s >= thr).astype(int)
    return dict(AUC=roc_auc_score(y, s), sensitivity=(p[y == 1] == 1).mean(), specificity=(p[y == 0] == 0).mean())


def cv_eval(X, y, g, mdl, grouped=True, reps=3):
    rows = []
    for r in range(reps):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=r) if grouped else StratifiedKFold(5, shuffle=True, random_state=r)
        for tr, va in cv.split(X, y, g):
            m, thr = fit_with_threshold(mdl, X[tr], y[tr], g[tr], r, grouped)
            rows.append(metrics(y[va], scores(m, X[va]), thr))
    d = pd.DataFrame(rows)
    return {f"cv_{k}": d[k].mean() for k in d} | {f"cv_{k}_sd": d[k].std() for k in d}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--coswara", required=True)
    ap.add_argument("--model", default="mfcc"); ap.add_argument("--target", default="covid")
    a = ap.parse_args()
    work = Path(a.work); (work / "models").mkdir(exist_ok=True)
    meta = load_metadata(a.coswara)
    split = pd.read_csv(work / "split.csv").set_index("id").split
    emb = pd.read_parquet(work / f"emb_{a.model}.parquet")
    emb = emb[emb.index.get_level_values("id").isin(split.index)]
    res = []

    def run(cfg, E, test=True, grouped=True):
        ids = np.asarray(E.index.get_level_values("id") if isinstance(E.index, pd.MultiIndex) else E.index)
        is_tr = split.loc[ids].values == "train"
        X, y = E.values.astype(np.float32), meta.loc[ids, a.target].values
        for mdl in models():
            r = dict(embedding=a.model, config=cfg, grouped_cv=grouped, classifier=mdl,
                     n_train=int(is_tr.sum()), n_test=int((~is_tr).sum()), pos_train=int(y[is_tr].sum()))
            r |= cv_eval(X[is_tr], y[is_tr], ids[is_tr], mdl, grouped)
            if test:
                m, thr = fit_with_threshold(mdl, X[is_tr], y[is_tr], ids[is_tr])
                r |= {f"test_{k}": v for k, v in metrics(y[~is_tr], scores(m, X[~is_tr]), thr).items()}
                joblib.dump(dict(model=m, threshold=thr, columns=list(E.columns), embedding=a.model, config=cfg),
                            work / "models" / f"{a.model}_{cfg.split()[0]}_{mdl}.joblib")
            res.append(r)
            print(cfg, "groupée" if grouped else "NON groupée", mdl,
                  f"CV AUC={r['cv_AUC']:.3f}±{r['cv_AUC_sd']:.3f}",
                  f"test AUC={r.get('test_AUC', np.nan):.3f} Se={r.get('test_sensitivity', np.nan):.2f} Sp={r.get('test_specificity', np.nan):.2f}",
                  flush=True)

    for mod in MODALITIES:
        run(mod, emb.xs(mod, level="modality"))
    run("fusion (4 modalités concaténées)", emb.unstack("modality").dropna())
    run("pooled (4 enreg./participant)", emb, test=False, grouped=True)
    run("pooled (4 enreg./participant)", emb, test=False, grouped=False)
    pd.DataFrame(res).to_csv(work / f"supervised_{a.model}_{a.target}.csv", index=False)


if __name__ == "__main__":
    main()
