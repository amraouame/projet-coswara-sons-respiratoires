"""Étape 1b : exploration des données (après le split, statistiques descriptives seulement).
Produit : <work>/exploration.md (tableaux) et <work>/figures/exploration.png
 - effectifs par statut détaillé, sexe, tranche d'âge, période, par split ;
 - lien période / statut COVID (facteur de confusion potentiel) ;
 - durée utile et nombre d'épisodes par modalité après prétraitement.
Usage : python 01b_explore.py --work work --coswara data/coswara
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import MODALITIES, load_metadata

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True); ap.add_argument("--coswara", required=True)
a = ap.parse_args()
w = Path(a.work); (w / "figures").mkdir(exist_ok=True)
meta = load_metadata(a.coswara)
split = pd.read_csv(w / "split.csv").set_index("id")
d = meta.loc[split.index].copy(); d["split"] = split.split
d["age"] = pd.to_numeric(d.a, errors="coerce")
d["age_bin"] = pd.cut(d.age, [0, 30, 45, 60, 120]).astype(str)
d["period"] = np.where(pd.to_datetime(d.record_date) < "2021-01-01", "2020", "2021")
rec = pd.read_csv(w / "recordings.csv")
out = [f"# Exploration des données\n\n{len(d)} participants, {d.covid.sum()} COVID+ ({d.covid.mean():.1%}).\n"]
for col in ["covid_status", "g", "age_bin", "period"]:
    t = pd.crosstab(d[col], d.split, margins=True, margins_name="total")
    out.append(f"## {col}\n\n" + t.to_markdown())
pc = pd.crosstab(d.period, d.covid, normalize="index").round(3)
pc.columns = ["COVID−", "COVID+"]
out.append("## Part de COVID+ par période (confusion possible)\n\n" + pc.to_markdown())
out.append("## Âge (années)\n\n" + d.groupby("covid").age.describe().round(1).to_markdown())
ok = rec[rec.status == "ok"]
out.append("## Enregistrements retenus après prétraitement\n\n" +
           rec.groupby("modality").status.value_counts().unstack(fill_value=0).to_markdown() + "\n\n" +
           ok.groupby("modality")[["dur_clean", "n_seg"]].median().round(2).to_markdown())
(w / "exploration.md").write_text("\n\n".join(out))

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
d.covid_status.value_counts().plot.barh(ax=ax[0], color="#4c78a8"); ax[0].set_title("Statut déclaré (participants)")
for v, c in [(0, "#9aa5b1"), (1, "#d1495b")]:
    ax[1].hist(d.age[d.covid == v].dropna(), bins=30, alpha=.6, color=c, label="COVID+" if v else "COVID−")
ax[1].legend(); ax[1].set_title("Âge par statut"); ax[1].set_xlabel("années")
ok.boxplot(column="dur_clean", by="modality", ax=ax[2], showfliers=False); ax[2].set_title("Durée utile après segmentation (s)")
ax[2].set_xlabel(""); fig.suptitle(""); plt.setp(ax[2].get_xticklabels(), rotation=20)
fig.tight_layout(); fig.savefig(w / "figures" / "exploration.png", dpi=130)
print("\n\n".join(out))
