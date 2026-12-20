# Projet 10 : sons respiratoires, embeddings audio et clustering de pathologies

**Groupe 1 :** Amr Aouame, Khalil Lahouiti, Réda Issami · Module Machine Learning, décembre 2026

Peut-on détecter le COVID-19 dans une toux ou une respiration enregistrée au téléphone, à partir
de représentations audio pré-entraînées et gelées ? On compare quatre représentations (MFCC,
wav2vec 2.0, CLAP, BEATs) sur 954 participants du corpus ouvert Coswara, sans étiquettes
(ACP, UMAP, K-means, GMM, HDBSCAN) puis avec étiquettes (baselines Dummy et régression logistique,
SVM, LightGBM, kNN), avec une validation croisée groupée par participant.

Résultat principal : BEATs atteint une AUC de 0,764 en CV groupée et 0,799 sur le test (toux forte),
contre 0,688 pour les MFCC ; aucune structure non supervisée ne suit le statut COVID ; ne pas grouper
la validation par participant gonfle l'AUC de 2 à 6 points.

## Livrables

| livrable | emplacement |
|---|---|
| rapport LaTeX (sources et PDF) | `rapport/latex/`, `rapport/Rapport_Projet10_Groupe1_LaTeX.pdf` |
| rapport (Word et PDF) | `rapport/Rapport_Projet10_Groupe1.docx`, `rapport/Rapport_Projet10_Groupe1.pdf` |
| rapport (Markdown, lisible sur GitHub) | `RAPPORT.md` |
| présentation orale (31 diapositives, notes de l'orateur) | `presentation/Presentation_Projet10_Groupe1.pdf`, `.pptx`, `_editable.pptx` (modifiable) |
| code source | `scripts/`, `app/`, `third_party/beats/` |
| reproduction | `run_all.sh`, `requirements.txt` (versions testées), `Dockerfile` |
| données utilisées | `donnees/` (voir ci-dessous) |
| résultats et figures | `results/`, `results/figures/` |
| prototype et déploiement | `app/app.py` (Gradio), `app/streamlit_app.py` (Streamlit), `models/demo.joblib`, `Dockerfile` |

## Données

Source : [Coswara](https://github.com/iiscleap/Coswara-Data) (IISc Bangalore, licence CC BY 4.0).
Sous-ensemble : 22 dossiers de dates (20200502, puis 20200820 à 20210816), 954 participants,
4 enregistrements respiratoires chacun (respiration profonde et superficielle, toux forte et légère).

`donnees/` contient :
- `metadonnees_participants.csv` : statut, âge, sexe, date, symptômes des 954 participants ;
- `split.csv` : séparation train / test par participant (faite avant tout prétraitement) ;
- `recordings.csv`, `segments.csv` : enregistrements retenus et épisodes détectés ;
- `embeddings/emb_{mfcc,wav2vec2,clap,beats}.parquet` : les vecteurs extraits par les encodeurs gelés
  (index = participant, modalité). Ils suffisent pour relancer les étapes 3 à 10 sans l'audio.

L'audio brut (3,2 Go) n'est pas versionné : `scripts/00_fetch_subset.sh` le retélécharge.

## Installation et reproduction

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh data work        # environ 3 h sur 4 cœurs CPU
```

| script | rôle |
|---|---|
| `00_fetch_subset.sh` | téléchargement du sous-ensemble et des poids BEATs |
| `00b_split.py` | split train/test **par participant** (80/20, stratifié), avant tout ajustement |
| `01_preprocess.py` | 16 kHz mono, passe-haut 50 Hz, normalisation, segmentation des épisodes, filtre qualité |
| `01b_explore.py` | exploration des données |
| `02_embeddings.py` | MFCC, wav2vec 2.0 (couche 6), CLAP (HTSAT), BEATs iter3+ ; encodeurs gelés, vecteurs sauvegardés |
| `03_unsupervised.py` | UMAP + HDBSCAN, K-means, GMM ; silhouette, ARI, NMI (train) |
| `04_supervised.py` | Dummy, régression logistique, SVM, ACP+SVM, LightGBM, kNN ; CV groupée + test final |
| `05_interpret.py` | permutation, SHAP, erreurs par sous-groupe, facteurs de confusion |
| `06_summary.py` | tableaux de synthèse (`results/summary.md`) |
| `07_bootstrap_test.py` | intervalles de confiance bootstrap de l'AUC test |
| `08_nested_cv.py` | validation croisée imbriquée (grid search groupé) |
| `09_anomaly.py` | détection d'anomalies (Isolation Forest, LOF) |
| `10_figures.py` | figure de synthèse des AUC |

Poids des encodeurs : Hugging Face (`facebook/wav2vec2-base`, `laion/clap-htsat-unfused`).
BEATs : code de [microsoft/unilm](https://github.com/microsoft/unilm/tree/master/beats) (licence MIT)
dans `third_party/beats/` ; poids `BEATs_iter3_plus_AS2M.pt` (copie HF `lpepino/beats_ckpts` du fichier
officiel). Derrière un proxy : `export HF_HUB_DISABLE_XET=1`.

## Démo et déploiement

```bash
python app/app.py --bundle models/demo.joblib          # http://localhost:7860
# ou
docker build -t coswara-demo . && docker run -p 7860:7860 coswara-demo
```

### Application Streamlit

Cinq onglets : démo (déposer ou enregistrer une toux), participants du test (AUC, ROC, sans réseau),
données, résultats (graphiques interactifs) et embeddings (ACP ou UMAP).

```powershell
# Windows (PowerShell), depuis la racine du dépôt
py -m pip install -r requirements.txt
py -m streamlit run app/streamlit_app.py           # http://localhost:8501
```

```bash
# Linux / macOS
streamlit run app/streamlit_app.py
```

Au premier calcul, l'onglet Démo télécharge l'encodeur CLAP depuis Hugging Face (environ 600 Mo).
Déploiement public gratuit possible sur Streamlit Community Cloud (fichier principal `app/streamlit_app.py`).

`models/demo.joblib` = CLAP + SVM sur la toux forte (AUC CV 0,746, test 0,764), plus léger que BEATs.
Le modèle BEATs se charge avec `--bundle work/models/beats_cough-heavy_PCA+SVM.joblib`.
Déploiement public gratuit : créer un Space Hugging Face (SDK Gradio) et y pousser `app/`, `scripts/`,
`requirements.txt` et `models/demo.joblib`.

Avertissement : prototype pédagogique, pas un outil de diagnostic.
