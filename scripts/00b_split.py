"""Étape 0b : séparation train / test PAR PARTICIPANT, avant tout prétraitement ajusté.
Le test (20 %, stratifié sur le statut COVID) n'est utilisé qu'une fois, pour l'évaluation finale.
La validation se fait par validation croisée groupée à l'intérieur du train.
Note : le prétraitement (01) est sans paramètre appris (filtre fixe, seuils fixes), donc applicable
à tous les fichiers sans fuite ; tout ce qui s'ajuste (standardisation, ACP, UMAP, modèles) est
ajusté sur le train uniquement.
Usage : python 00b_split.py --raw data/raw --coswara data/coswara --out work
"""
import argparse, glob
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from common import load_metadata

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True); ap.add_argument("--coswara", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
meta = load_metadata(a.coswara)
ids = sorted({Path(p).name for p in glob.glob(f"{a.raw}/*/*") if Path(p).is_dir()})
ids = [i for i in ids if i in meta.index]
tr, te = train_test_split(ids, test_size=0.2, stratify=meta.loc[ids, "covid"], random_state=42)
s = pd.DataFrame({"id": tr + te, "split": ["train"] * len(tr) + ["test"] * len(te)})
s["covid"] = meta.loc[s.id, "covid"].values
Path(a.out).mkdir(parents=True, exist_ok=True)
s.to_csv(Path(a.out) / "split.csv", index=False)
print(s.groupby("split").covid.agg(["count", "sum"]))
