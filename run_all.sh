#!/usr/bin/env bash
# Reproduit toutes les expériences. Usage : bash run_all.sh [dossier_data] [dossier_work]
set -euo pipefail
S=$(cd "$(dirname "$0")/scripts" && pwd); DATA=$(mkdir -p "${1:-data}" && cd "${1:-data}" && pwd); WORK=$(mkdir -p "${2:-work}" && cd "${2:-work}" && pwd)
export HF_HUB_DISABLE_XET=1
bash $S/00_fetch_subset.sh "$DATA"
python $S/00b_split.py   --raw "$DATA/raw" --coswara "$DATA/coswara" --out "$WORK"
python $S/01_preprocess.py --raw "$DATA/raw" --coswara "$DATA/coswara" --out "$WORK"
python $S/01b_explore.py --work "$WORK" --coswara "$DATA/coswara"
for M in mfcc wav2vec2 clap beats; do
  python $S/02_embeddings.py --work "$WORK" --model $M --beats_ckpt "$DATA/checkpoints/BEATs_iter3_plus_AS2M.pt"
  python $S/03_unsupervised.py --work "$WORK" --coswara "$DATA/coswara" --model $M
  python $S/04_supervised.py  --work "$WORK" --coswara "$DATA/coswara" --model $M
  python $S/08_nested_cv.py   --work "$WORK" --coswara "$DATA/coswara" --model $M
  python $S/09_anomaly.py     --work "$WORK" --coswara "$DATA/coswara" --model $M
done
python $S/05_interpret.py --work "$WORK" --coswara "$DATA/coswara" --model mfcc --config cough-heavy --clf LightGBM
python $S/05_interpret.py --work "$WORK" --coswara "$DATA/coswara" --model clap --config cough-heavy --clf SVM
python $S/05_interpret.py --work "$WORK" --coswara "$DATA/coswara" --model beats --config cough-heavy --clf PCA+SVM
python $S/07_bootstrap_test.py --work "$WORK" --coswara "$DATA/coswara"
python $S/06_summary.py --work "$WORK"
python $S/10_figures.py "$WORK" "$WORK/figures/auc_encodeurs.png"
