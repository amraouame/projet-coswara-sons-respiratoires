"""Étape 10 : figure de synthèse des AUC (meilleur classifieur par encodeur et par modalité).
Usage : python 10_figures.py <work> <work>/figures/auc_encodeurs.png"""
import sys, glob, pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
w=sys.argv[1]; out=sys.argv[2]
s=pd.concat([pd.read_csv(f) for f in glob.glob(f"{w}/supervised_*_covid.csv")])
g=s[s.grouped_cv & ~s.config.str.startswith("pooled") & (s.classifier!="Dummy")]
b=g.sort_values("cv_AUC",ascending=False).groupby(["config","embedding"]).head(1)
cfg=["breathing-deep","breathing-shallow","cough-heavy","cough-shallow","fusion (4 modalités concaténées)"]
lab=["Respiration\nprofonde","Respiration\nsuperficielle","Toux\nforte","Toux\nlégère","Fusion des\n4 modalités"]
enc=[("mfcc","MFCC (référence)","#257de0"),("wav2vec2","wav2vec 2.0","#f47230"),("clap","CLAP","#00b894"),("beats","BEATs","#f2a600")]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
fig,ax=plt.subplots(figsize=(10,4.6)); x=np.arange(len(cfg)); wd=0.2
for i,(e,n,c) in enumerate(enc):
    v=[b[(b.config==k)&(b.embedding==e)].cv_AUC.iloc[0] for k in cfg]
    sd=[b[(b.config==k)&(b.embedding==e)].cv_AUC_sd.iloc[0] for k in cfg]
    ax.bar(x+(i-1.5)*wd, np.array(v)-0.5, wd-0.03, bottom=0.5, color=c, label=n, yerr=sd, error_kw=dict(ecolor="#555",lw=1,capsize=2))
ax.axhline(0.5,color="#666",lw=1,ls="--"); ax.text(-0.45,0.492,"hasard (baseline Dummy, AUC 0,5)",ha="left",va="top",fontsize=9,color="#444")
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0.45,0.85); ax.set_ylabel("AUC en CV groupée (meilleur classifieur)")
for sp in ["top","right"]: ax.spines[sp].set_visible(False)
ax.grid(axis="y",color="#e5e5e5"); ax.set_axisbelow(True); ax.legend(ncol=4,frameon=False,loc="upper left")
fig.tight_layout(); fig.savefig(out,dpi=200)
