"""Étape 2 : embeddings gelés, moyenne temporelle par enregistrement.
  --model mfcc     : référence. 20 MFCC + Δ + ΔΔ, moyenne et écart-type -> 120 dim.
  --model wav2vec2 : facebook/wav2vec2-base (gelé), moyenne temporelle d'une couche cachée -> 768 dim.
  --model clap     : laion/clap-htsat-unfused, embedding audio (déjà agrégé par le modèle) -> 512 dim.
  --model beats    : BEATs iter3+ AS2M (gelé), moyenne temporelle de la dernière couche -> 768 dim.
Les modèles pré-entraînés sont téléchargés depuis huggingface.co au premier lancement.
Sortie : <work>/emb_<model>.parquet (index = id, modality ; colonnes = dimensions)
Usage : python 02_embeddings.py --work work --model mfcc
"""
import argparse, glob, os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from pathlib import Path
import numpy as np, pandas as pd, librosa
from common import SR


def mfcc_embed(y):
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, n_fft=512, hop_length=160, n_mels=64)
    f = np.vstack([m, librosa.feature.delta(m), librosa.feature.delta(m, order=2)])
    return np.concatenate([f.mean(1), f.std(1)])


def make_wav2vec2(layer):
    import torch
    from transformers import AutoFeatureExtractor, Wav2Vec2Model
    name = "facebook/wav2vec2-base"
    fe, model = AutoFeatureExtractor.from_pretrained(name), Wav2Vec2Model.from_pretrained(name).eval()

    @torch.no_grad()
    def f(y):
        y = y[: 30 * SR]  # au plus 30 s par enregistrement (mémoire)
        x = fe(y, sampling_rate=SR, return_tensors="pt").input_values
        h = model(x, output_hidden_states=True).hidden_states[layer][0]  # (T, 768)
        return h.mean(0).numpy()
    return f


def make_clap():
    import torch
    from transformers import ClapModel, ClapProcessor
    name = "laion/clap-htsat-unfused"
    proc, model = ClapProcessor.from_pretrained(name), ClapModel.from_pretrained(name).eval()

    @torch.no_grad()
    def f(y):
        y48 = librosa.resample(y, orig_sr=SR, target_sr=48000)  # CLAP attend du 48 kHz ; 10 premières s (fenêtre du modèle, déterministe)
        x = proc(audio=y48[: 10 * 48000], sampling_rate=48000, return_tensors="pt")
        o = model.get_audio_features(**x)
        o = getattr(o, "pooler_output", o)  # transformers >= 5 renvoie un objet ; < 5 un tenseur
        return o[0].numpy()
    return f


def make_beats(ckpt):
    """BEATs iter3+ AS2M (Microsoft, code de microsoft/unilm copié dans third_party/beats).
    Poids : BEATs_iter3_plus_AS2M.pt (officiels sur OneDrive ; copie HF lpepino/beats_ckpts).
    Chargés en mode poids seuls (weights_only=True) : aucun code du fichier n'est exécuté."""
    import sys, torch
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "third_party" / "beats"))
    from BEATs import BEATs, BEATsConfig
    c = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = BEATs(BEATsConfig(c["cfg"]))
    model.load_state_dict(c["model"]); model.eval()

    @torch.no_grad()
    def f(y):
        x = torch.from_numpy(y[: 30 * SR]).float()[None]
        h = model.extract_features(x, padding_mask=torch.zeros_like(x, dtype=torch.bool))[0][0]  # (T, 768)
        return h.mean(0).numpy()
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--model", choices=["mfcc", "wav2vec2", "clap", "beats"], default="mfcc")
    ap.add_argument("--layer", type=int, default=6,
                    help="couche de wav2vec2 (les couches intermédiaires sont souvent plus 'acoustiques')")
    ap.add_argument("--beats_ckpt", default="checkpoints/BEATs_iter3_plus_AS2M.pt")
    a = ap.parse_args()
    work = Path(a.work)
    fn = {"mfcc": lambda: mfcc_embed, "wav2vec2": lambda: make_wav2vec2(a.layer), "clap": make_clap, "beats": lambda: make_beats(a.beats_ckpt)}[a.model]()
    rows, idx = [], []
    files = sorted(glob.glob(str(work / "clean" / "*.npy")))
    for i, f in enumerate(files):
        pid, mod = Path(f).stem.split("_", 1)
        rows.append(fn(np.load(f))); idx.append((pid, mod))
        if i % 500 == 0:
            print(f"{i}/{len(files)}")
    df = pd.DataFrame(np.vstack(rows), index=pd.MultiIndex.from_tuples(idx, names=["id", "modality"]))
    if a.model == "mfcc":  # noms lisibles pour l'interprétabilité
        base = [f"{t}{i}" for t in ("mfcc", "dmfcc", "ddmfcc") for i in range(20)]
        df.columns = [f"{b}_{s}" for s in ("mean", "std") for b in base]
    else:
        df.columns = [f"d{j}" for j in range(df.shape[1])]
    df.to_parquet(work / f"emb_{a.model}.parquet")
    print(df.shape)


if __name__ == "__main__":
    main()
