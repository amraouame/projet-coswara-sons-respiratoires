"""Étape 6 : tableaux de synthèse (Markdown) pour le rapport.
Usage : python 06_summary.py --work work
"""
import argparse, glob
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args()
w = Path(a.work); out = []
sup = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(w / "supervised_*_covid.csv")))])
g = sup[sup.grouped_cv]
t = g.assign(CV_AUC=g.cv_AUC.round(3).astype(str) + " ± " + g.cv_AUC_sd.round(3).astype(str))
cols = ["embedding", "config", "classifier", "CV_AUC", "test_AUC", "test_sensitivity", "test_specificity"]
out.append("## Supervisé (CV groupée sur le train, puis test)\n\n" + t[cols].round(3).to_markdown(index=False))
best = g[~g.config.str.startswith("pooled")].sort_values("cv_AUC", ascending=False).groupby("embedding").head(1)
out.append("## Meilleure configuration par encodeur (choisie sur la CV, pas sur le test)\n\n" + best[cols[:3] + ["cv_AUC"] + cols[4:]].round(3).to_markdown(index=False))
p = sup[sup.config.str.startswith("pooled")].pivot_table(index=["embedding", "classifier"], columns="grouped_cv", values="cv_AUC")
p.columns = ["CV non groupée" if not c else "CV groupée" for c in p.columns]
p["écart (fuite)"] = p["CV non groupée"] - p["CV groupée"]
out.append("## Effet de fuite : 4 enregistrements par participant\n\n" + p.round(3).to_markdown())
uns = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(w / "unsupervised_*.csv")))])
out.append("## Non supervisé (train)\n\n" + uns[["model", "modality", "method", "k", "noise_frac", "silhouette", "ARI_covid", "NMI_covid",
                                       "NMI_status3", "NMI_any_symptom", "NMI_g", "NMI_period"]].round(3).to_markdown(index=False))
(w / "summary.md").write_text("\n\n".join(out)); print("\n\n".join(out)[:3000])
