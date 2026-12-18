"""Étape 7 : intervalles de confiance bootstrap (2000 tirages, par participant) de l'AUC test
du meilleur modèle de chaque encodeur. Le meilleur modèle est choisi sur l'AUC de CV groupée
(jamais sur le test), parmi les configurations mono-modalité.
Sortie : <work>/bootstrap_test.csv
Usage : python 07_bootstrap_test.py --work work --coswara data/coswara
"""
import argparse, glob
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score
from common import MODALITIES, load_metadata

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True); ap.add_argument("--coswara", required=True)
ap.add_argument("--n_boot", type=int, default=2000)
a = ap.parse_args()
work = Path(a.work)
meta = load_metadata(a.coswara)
split = pd.read_csv(work / "split.csv").set_index("id").split
sup = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(work / "supervised_*_covid.csv")))])
sup = sup[sup.grouped_cv & sup.config.isin(MODALITIES) & (sup.classifier != "Dummy")]
best = sup.sort_values("cv_AUC", ascending=False).groupby("embedding").head(1)
rng = np.random.default_rng(0)
rows = []
for _, r in best.iterrows():
    tag = f"{r.embedding}_{r.config}_{r.classifier}"
    emb = pd.read_parquet(work / f"emb_{r.embedding}.parquet").xs(r.config, level="modality")
    emb = emb[emb.index.isin(split.index)]
    te = emb[split.loc[emb.index].values == "test"]
    m = joblib.load(work / "models" / f"{tag}.joblib")["model"]
    X, y = te.values.astype(np.float32), meta.loc[te.index, "covid"].values
    s = m.decision_function(X) if hasattr(m, "decision_function") else m.predict_proba(X)[:, 1]
    bs = []
    for _ in range(a.n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            bs.append(roc_auc_score(y[i], s[i]))
    rows.append(dict(model=tag, cv_AUC=r.cv_AUC, test_AUC=roc_auc_score(y, s),
                     ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5), n=len(y), pos=int(y.sum())))
    print(f"{tag} AUC={rows[-1]['test_AUC']:.3f} IC95=[{rows[-1]['ci_low']:.3f}, {rows[-1]['ci_high']:.3f}] n={len(y)} pos={y.sum()}")
pd.DataFrame(rows).round(4).to_csv(work / "bootstrap_test.csv", index=False)
