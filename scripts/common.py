"""Paramètres et fonctions partagés (projet 10 : sons respiratoires Coswara)."""
from pathlib import Path
import numpy as np
import pandas as pd

SR = 16000                      # fréquence cible (attendue par wav2vec 2.0 / BEATs)
MODALITIES = ["breathing-deep", "breathing-shallow", "cough-heavy", "cough-shallow"]
POS = {"positive_mild", "positive_moderate", "positive_asymp"}
NEG = {"healthy", "no_resp_illness_exposed", "resp_illness_not_identified", "recovered_full"}
# HYPOTHÈSE : 'under_validation' est exclu (statut inconnu).
SYMPTOMS = ["cough", "fever", "cold", "bd", "st", "ftg", "mp", "loss_of_smell", "diarrhoea"]


def load_metadata(coswara_dir: Path) -> pd.DataFrame:
    d = pd.read_csv(Path(coswara_dir) / "combined_data.csv")
    d = d[d.covid_status.isin(POS | NEG)].copy()
    d["covid"] = d.covid_status.isin(POS).astype(int)
    for s in SYMPTOMS:
        d[s] = d[s].astype(str).str.lower().eq("true").astype(int)
    d["any_symptom"] = (d[SYMPTOMS].sum(axis=1) > 0).astype(int)
    # Étiquette à 3 classes pour le non supervisé : sain asymptomatique / symptomatique non-COVID / COVID+
    d["status3"] = np.where(d.covid == 1, "covid+", np.where(d.any_symptom == 1, "symptomatique", "sain"))
    return d.set_index("id")


def load_quality(coswara_dir: Path) -> dict:
    """Annotations de qualité Coswara : 0 = mauvais, 1 = correct, 2 = excellent."""
    q = {}
    for m in MODALITIES:
        f = Path(coswara_dir) / "annotations" / f"{m}_labels.csv"
        a = pd.read_csv(f, skipinitialspace=True)
        for fn, v in zip(a.iloc[:, 0], a.iloc[:, 1]):
            q[fn] = v
    return q
