"""Étape 5 : interprétabilité et analyse des erreurs.
 a) Importance par permutation (AUC, sur le TEST) du modèle sauvegardé.
 b) SHAP (TreeExplainer) si le modèle est LightGBM : graphe de synthèse sur le test.
 c) Analyse des erreurs sur le test : taux d'erreur par sous-groupe (statut détaillé,
    symptômes, sexe, âge, période d'enregistrement).
 d) Contrôle des facteurs de confusion : peut-on prédire la PÉRIODE d'enregistrement ou le SEXE
    à partir des mêmes embeddings (CV groupée sur le train) ? Et l'AUC COVID reste-t-elle
    la même quand on se restreint à une seule période ?
Usage : python 05_interpret.py --work work --coswara data/coswara --model mfcc --config cough-heavy --clf LightGBM
"""
import argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier
from common import load_metadata

warnings.filterwarnings("ignore")


def get_X(emb, cfg):
    if cfg.startswith("fusion"):
        E = emb.unstack("modality").dropna()
        E.columns = [f"{m}:{c}" for c, m in E.columns]
        return E
    return emb.xs(cfg, level="modality")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--coswara", required=True)
    ap.add_argument("--model", default="mfcc"); ap.add_argument("--config", default="cough-heavy")
    ap.add_argument("--clf", default="LightGBM")
    a = ap.parse_args()
    work = Path(a.work); figd = work / "figures"; figd.mkdir(exist_ok=True)
    tag = f"{a.model}_{a.config}_{a.clf}"
    meta = load_metadata(a.coswara)
    meta["period"] = (pd.to_datetime(meta.record_date) >= "2021-01-01").astype(int)
    meta["age_bin"] = pd.cut(pd.to_numeric(meta.a, errors="coerce"), [0, 30, 45, 60, 120]).astype(str)
    split = pd.read_csv(work / "split.csv").set_index("id").split
    emb = pd.read_parquet(work / f"emb_{a.model}.parquet")
    E = get_X(emb, a.config)
    E = E[E.index.isin(split.index)]
    tr = split.loc[E.index].values == "train"
    b = joblib.load(work / "models" / f"{tag}.joblib")
    m, thr = b["model"], b["threshold"]
    Xte, yte = E.values[~tr].astype(np.float32), meta.loc[E.index[~tr], "covid"].values
    names = list(E.columns)
    out = []

    # a) permutation
    pi = permutation_importance(m, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=0, n_jobs=2)
    imp = pd.DataFrame({"feature": names, "mean": pi.importances_mean, "sd": pi.importances_std}).sort_values("mean", ascending=False)
    imp.to_csv(work / f"permutation_{tag}.csv", index=False)
    out.append("Importance par permutation (baisse d'AUC sur le test), top 10 :\n" + imp.head(10).round(4).to_string(index=False))
    top = imp.head(15)[::-1]
    plt.figure(figsize=(6, 5)); plt.barh(top.feature, top["mean"], xerr=top.sd, color="#4c78a8")
    plt.xlabel("Baisse d'AUC quand la variable est permutée"); plt.title(f"Permutation — {tag}")
    plt.tight_layout(); plt.savefig(figd / f"permutation_{tag}.png", dpi=130); plt.close()

    # b) SHAP
    if a.clf == "LightGBM":
        import shap
        sv = shap.TreeExplainer(m).shap_values(Xte)
        sv = sv[1] if isinstance(sv, list) else sv
        shap.summary_plot(sv, pd.DataFrame(Xte, columns=names), max_display=15, show=False)
        plt.title(f"SHAP — {tag}"); plt.tight_layout(); plt.savefig(figd / f"shap_{tag}.png", dpi=130); plt.close()
        out.append("SHAP : graphe enregistré.")

    # c) erreurs par sous-groupe
    s = m.decision_function(Xte) if hasattr(m, "decision_function") else m.predict_proba(Xte)[:, 1]
    d = meta.loc[E.index[~tr]].copy(); d["pred"] = (s >= thr).astype(int); d["err"] = d.pred != d.covid
    blocks = []
    for col in ["covid_status", "any_symptom", "g", "age_bin", "period"]:
        t = d.groupby(col).agg(n=("err", "size"), taux_erreur=("err", "mean"), pred_pos=("pred", "mean"))
        t.index = [f"{col}={i}" for i in t.index]; blocks.append(t)
    err = pd.concat(blocks).round(3); err.to_csv(work / f"errors_{tag}.csv")
    out.append("Erreurs sur le test par sous-groupe :\n" + err.to_string())

    # d) facteurs de confusion
    Xtr, gtr = E.values[tr].astype(np.float32), np.asarray(E.index[tr])
    lt = meta.loc[E.index[tr]]
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    clf = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1, n_jobs=2)
    conf = {}
    for t in ["period"]:
        p = cross_val_predict(clf, Xtr, lt[t].values, groups=gtr, cv=cv, method="predict_proba")[:, 1]
        conf[f"AUC prédire {t}"] = roc_auc_score(lt[t].values, p)
    gm = lt.g.isin(["male", "female"]).values
    p = cross_val_predict(clf, Xtr[gm], (lt.g[gm] == "female").astype(int).values, groups=gtr[gm], cv=cv, method="predict_proba")[:, 1]
    conf["AUC prédire sexe"] = roc_auc_score((lt.g[gm] == "female").astype(int).values, p)
    for per in [0, 1]:
        k = (lt.period == per).values
        y = lt.covid.values[k]
        if y.sum() >= 15 and (1 - y).sum() >= 15:
            p = cross_val_predict(clf, Xtr[k], y, groups=gtr[k], cv=cv, method="predict_proba")[:, 1]
            conf[f"AUC COVID dans la période {2020 + per} seule (n={k.sum()}, pos={y.sum()})"] = roc_auc_score(y, p)
    out.append("Contrôle des confusions (CV groupée sur le train) :\n" + "\n".join(f"  {k}: {v:.3f}" for k, v in conf.items()))
    txt = "\n\n".join(out); print(txt)
    (work / f"interpret_{tag}.txt").write_text(txt)


if __name__ == "__main__":
    main()
