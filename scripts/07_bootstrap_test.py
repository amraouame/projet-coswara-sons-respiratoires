"""Étape 7 : intervalle de confiance bootstrap (2000 tirages) de l AUC test des meilleurs modèles par encodeur.
Usage : python 07_bootstrap_test.py --work work --coswara data/coswara"""
import sys, numpy as np, pandas as pd, joblib
import argparse; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); ap=argparse.ArgumentParser(); ap.add_argument('--work'); ap.add_argument('--coswara'); A=ap.parse_args(); import os; os.chdir(A.work)
from common import load_metadata
meta=load_metadata(A.coswara); split=pd.read_csv('split.csv').set_index('id').split
rng=np.random.default_rng(0)
for tag,mod in [('clap_cough-heavy_SVM','cough-heavy'),('wav2vec2_breathing-deep_PCA+SVM','breathing-deep'),('mfcc_breathing-deep_LightGBM','breathing-deep'),('beats_cough-heavy_PCA+SVM','cough-heavy')]:
    emb=pd.read_parquet(f"emb_{tag.split('_')[0]}.parquet").xs(mod,level='modality')
    emb=emb[emb.index.isin(split.index)]; te=emb[split.loc[emb.index].values=='test']
    b=joblib.load(f'models/{tag}.joblib'); m=b['model']; X=te.values.astype(np.float32); y=meta.loc[te.index,'covid'].values
    s=m.decision_function(X) if hasattr(m,'decision_function') else m.predict_proba(X)[:,1]
    from sklearn.metrics import roc_auc_score
    bs=[]
    for _ in range(2000):
        i=rng.integers(0,len(y),len(y))
        if y[i].min()!=y[i].max(): bs.append(roc_auc_score(y[i],s[i]))
    print(tag, f"AUC={roc_auc_score(y,s):.3f} IC95=[{np.percentile(bs,2.5):.3f}, {np.percentile(bs,97.5):.3f}] n={len(y)} pos={y.sum()}")
