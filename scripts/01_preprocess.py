"""Étape 1 : prétraitement.
- rééchantillonnage à 16 kHz mono
- filtre passe-haut Butterworth 50 Hz (bruit de manipulation / ronflement secteur basse fréquence)
- normalisation d'amplitude (pic)
- segmentation des épisodes (toux / cycles respiratoires) par détection d'énergie
Sortie : <out>/clean/<id>_<modalite>.npy (signal nettoyé, épisodes concaténés)
         <out>/segments.csv (une ligne par épisode)
         <out>/recordings.csv (une ligne par enregistrement retenu)
Usage : python 01_preprocess.py --raw data/raw --coswara data/coswara --out work
"""
import argparse, glob, os
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, librosa
from scipy.signal import butter, sosfiltfilt
from joblib import Parallel, delayed
from common import SR, MODALITIES, load_quality

SOS = butter(4, 50, btype="highpass", fs=SR, output="sos")
# Seuils de segmentation (HYPOTHÈSE, réglés à l'oreille sur quelques fichiers)
TOP_DB = {"cough": 30, "breathing": 40}   # la respiration est plus faible : seuil plus permissif
MIN_SEG = {"cough": 0.15, "breathing": 0.30}  # durée minimale d'un épisode (s)
MIN_TOTAL = 0.5                            # durée utile minimale par enregistrement (s)


def process(path):
    pid, mod = Path(path).parent.name, Path(path).stem
    try:
        y, sr = librosa.load(path, sr=SR, mono=True)
    except Exception as e:
        return None, [], f"lecture impossible: {e}"
    if len(y) < SR * 0.5:
        return None, [], "trop court"
    y = sosfiltfilt(SOS, y).astype(np.float32)
    y = y / (np.max(np.abs(y)) + 1e-8)
    kind = "cough" if mod.startswith("cough") else "breathing"
    iv = librosa.effects.split(y, top_db=TOP_DB[kind], frame_length=1024, hop_length=256)
    # fusion des intervalles séparés de moins de 100 ms
    merged = []
    for s, e in iv:
        if merged and s - merged[-1][1] < 0.1 * SR:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    segs = [(s, e) for s, e in merged if (e - s) >= MIN_SEG[kind] * SR]
    if not segs or sum(e - s for s, e in segs) < MIN_TOTAL * SR:
        return None, [], "pas d'épisode détecté"
    clean = np.concatenate([y[s:e] for s, e in segs])
    rows = [dict(id=pid, modality=mod, seg=i, start=s / SR, end=e / SR) for i, (s, e) in enumerate(segs)]
    return clean, rows, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--coswara", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out); (out / "clean").mkdir(parents=True, exist_ok=True)
    qual = load_quality(a.coswara)
    files = sorted(f for m in MODALITIES for f in glob.glob(f"{a.raw}/*/*/{m}.wav"))
    # filtre qualité : on écarte les enregistrements annotés 0 (mauvais)
    keep = [f for f in files if qual.get(f"{Path(f).parent.name}_{Path(f).stem}", 1) != 0]
    print(f"{len(files)} fichiers, {len(files) - len(keep)} écartés (qualité=0)")
    res = Parallel(n_jobs=a.jobs)(delayed(process)(f) for f in keep)
    recs, segs = [], []
    for f, (clean, rows, status) in zip(keep, res):
        pid, mod = Path(f).parent.name, Path(f).stem
        recs.append(dict(id=pid, modality=mod, status=status,
                         dur_clean=0 if clean is None else len(clean) / SR, n_seg=len(rows)))
        if clean is not None:
            np.save(out / "clean" / f"{pid}_{mod}.npy", clean)
            segs += rows
    pd.DataFrame(recs).to_csv(out / "recordings.csv", index=False)
    pd.DataFrame(segs).to_csv(out / "segments.csv", index=False)
    r = pd.DataFrame(recs)
    print(r.groupby("modality").status.value_counts().unstack(fill_value=0))
    print(r[r.status == "ok"].groupby("modality")[["dur_clean", "n_seg"]].median())


if __name__ == "__main__":
    main()
