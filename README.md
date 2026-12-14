# Projet 10 : sons respiratoires, embeddings audio et clustering de pathologies

Données : [Coswara](https://github.com/iiscleap/Coswara-Data) (IISc Bangalore, CC BY 4.0).
Sous-ensemble utilisé : 22 dossiers de dates (20200502 et 20200820 → 20210816), 954 participants,
4 enregistrements respiratoires chacun (respiration profonde / superficielle, toux forte / légère).

## Installation
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduire
```bash
bash run_all.sh data work        # télécharge (~3,5 Go), prétraite, extrait, évalue
```
Étapes (dans `scripts/`) :

| script | rôle |
|---|---|
| `00_fetch_subset.sh` | téléchargement du sous-ensemble, extraction des seuls fichiers respiratoires |
| `00b_split.py` | split train/test **par participant** (80/20, stratifié), fait avant tout ajustement |
| `01_preprocess.py` | 16 kHz mono, passe-haut 50 Hz, normalisation, segmentation des épisodes, filtre qualité |
| `02_embeddings.py` | MFCC (référence), wav2vec 2.0 base (couche 6), CLAP (HTSAT), BEATs iter3+ ; encodeurs gelés, vecteurs sauvegardés |
| `03_unsupervised.py` | UMAP + HDBSCAN, K-means, GMM ; silhouette, ARI/NMI (train) |
| `04_supervised.py` | SVM, PCA+SVM, LightGBM, kNN ; CV groupée par participant + test final |
| `05_interpret.py` | permutation, SHAP, erreurs par sous-groupe, contrôle des confusions |
| `06_summary.py` | tableaux Markdown pour le rapport |
| `07_bootstrap_test.py` | intervalles de confiance bootstrap de l'AUC test |

Les poids des encodeurs viennent de Hugging Face (`facebook/wav2vec2-base`, `laion/clap-htsat-unfused`).
BEATs : code de [microsoft/unilm](https://github.com/microsoft/unilm/tree/master/beats) (licence MIT) copié dans `third_party/beats/` ;
poids `BEATs_iter3_plus_AS2M.pt` téléchargés par `00_fetch_subset.sh` (copie HF `lpepino/beats_ckpts` du fichier officiel).
Si le téléchargement échoue derrière un proxy, `export HF_HUB_DISABLE_XET=1`.

## Démo (déploiement)
```bash
# models/demo.joblib = CLAP + SVM sur la toux forte (meilleur en CV). Variante légère sans PyTorch :
# cp work/models/mfcc_cough-heavy_LightGBM.joblib models/demo.joblib
python app/app.py --bundle models/demo.joblib          # http://localhost:7860
# ou
docker build -t coswara-demo . && docker run -p 7860:7860 coswara-demo
```
Pour un déploiement public gratuit : un Space Hugging Face (SDK Gradio) avec `app/`, `scripts/`,
`requirements.txt` et `models/demo.joblib`.

Avertissement : prototype pédagogique, pas un outil de diagnostic.
