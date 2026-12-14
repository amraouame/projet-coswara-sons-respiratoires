#!/usr/bin/env bash
# Télécharge un sous-ensemble de Coswara (iiscleap/Coswara-Data, CC BY 4.0)
# et n'extrait que les 4 enregistrements respiratoires par participant.
# Usage : bash 00_fetch_subset.sh <dossier_data> [dossiers de dates...]
set -euo pipefail
DATA=${1:-data}; shift || true
# Sous-ensemble par défaut : 20200820 -> 20210816 (riche en positifs) + 20200502 (sains)
DATES=${@:-"20200502 20200820 20200824 20200901 20200911 20200919 20200930 20201012 20201031 20201130 20201221 20210206 20210406 20210419 20210426 20210507 20210523 20210603 20210618 20210630 20210714 20210816"}
mkdir -p "$DATA/raw"
if [ ! -d "$DATA/coswara/.git" ]; then
  git clone --depth 1 --filter=blob:none --no-checkout https://github.com/iiscleap/Coswara-Data.git "$DATA/coswara"
fi
cd "$DATA/coswara"
git checkout HEAD -- combined_data.csv csv_labels_legend.json 'annotations/*'
for d in $DATES; do
  [ -d "../raw/$d" ] && { echo "skip $d"; continue; }
  echo ">> $d"
  git checkout HEAD -- "$d/*"
  cat "$d"/"$d".tar.gz.* | tar -xz -C ../raw --wildcards \
      '*/breathing-deep.wav' '*/breathing-shallow.wav' '*/cough-heavy.wav' '*/cough-shallow.wav' '*/metadata.json'
  rm -f "$d"/"$d".tar.gz.*   # libère la place
done
# Poids BEATs (iter3+ AS2M). Officiels : lien OneDrive du dépôt microsoft/unilm (beats/README.md).
# Copie Hugging Face utilisée ici (même fichier, 361 499 833 octets), chargée en mode poids seuls.
cd ..
mkdir -p checkpoints
[ -f checkpoints/BEATs_iter3_plus_AS2M.pt ] || HF_HUB_DISABLE_XET=1 python -c "from huggingface_hub import hf_hub_download as d; d('lpepino/beats_ckpts','BEATs_iter3_plus_AS2M.pt',local_dir='checkpoints')"
