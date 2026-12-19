"""Démo : estimation d'un score « COVID-19 » à partir d'un enregistrement de toux ou de respiration.
Prototype pédagogique, PAS un dispositif médical.
Chaîne identique à l'entraînement : 01_preprocess.process -> 02_embeddings -> modèle sauvegardé (04).
Lancement : python app/app.py --bundle work/models/<fichier>.joblib   (puis http://localhost:7860)
"""
import argparse, importlib, sys, tempfile
from pathlib import Path
import numpy as np, joblib, soundfile as sf, gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
pre = importlib.import_module("01_preprocess")
embm = importlib.import_module("02_embeddings")

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", default=str(Path(__file__).resolve().parent.parent / "models" / "demo.joblib"), help="modèle .joblib produit par 04_supervised.py")
ap.add_argument("--port", type=int, default=7860)
ap.add_argument("--beats_ckpt", default="checkpoints/BEATs_iter3_plus_AS2M.pt")
a = ap.parse_args()
B = joblib.load(a.bundle)
EMB = {"mfcc": lambda: embm.mfcc_embed, "wav2vec2": lambda: embm.make_wav2vec2(6), "clap": embm.make_clap,
       "beats": lambda: embm.make_beats(a.beats_ckpt)}[B["embedding"]]()
MOD = B["config"]


def predict(audio_path):
    if audio_path is None:
        return "Aucun fichier.", None
    # le nom du fichier décide du type de segmentation (toux / respiration)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "p" / f"{MOD}.wav"; p.parent.mkdir()
        y, sr = sf.read(audio_path, always_2d=True); sf.write(p, y.mean(1), sr)
        clean, segs, status = pre.process(str(p))
    if clean is None:
        return f"Enregistrement inutilisable : {status}.", None
    x = EMB(clean)[None, :].astype(np.float32)
    m = B["model"]
    s = float(m.decision_function(x)[0] if hasattr(m, "decision_function") else m.predict_proba(x)[0, 1])
    verdict = "au-dessus du seuil (profil proche des COVID+ du corpus)" if s >= B["threshold"] else "sous le seuil"
    txt = (f"Score : {s:.3f} (seuil {B['threshold']:.3f}) → {verdict}\n"
           f"{len(segs)} épisode(s) détecté(s), {len(clean) / 16000:.1f} s utiles.\n"
           "Prototype de recherche sur Coswara : ne remplace pas un test diagnostique.")
    return txt, (16000, clean)


demo = gr.Interface(
    fn=predict,
    inputs=gr.Audio(type="filepath", label=f"Enregistrement ({MOD})"),
    outputs=[gr.Textbox(label="Résultat"), gr.Audio(label="Signal après prétraitement (épisodes détectés)")],
    title="Sons respiratoires : score COVID-19 à partir d'embeddings audio gelés",
    description=f"Modèle : {B['embedding']} + classifieur, entraîné sur la modalité « {MOD} » de Coswara.",
)
demo.launch(server_name="0.0.0.0", server_port=a.port)
