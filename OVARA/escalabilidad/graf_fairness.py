from pathlib import Path
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
r=json.load(open(Path(__file__).resolve().parent / 'resultados/fairness.json'))
S1,S2,T2,REJ="#2a78d6","#eb6834","#52514e","#e1e0d9"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.grid":True,"grid.color":REJ,"axes.spines.top":False,
 "axes.spines.right":False,"axes.edgecolor":REJ,"axes.titleweight":"bold","axes.titlesize":10,"axes.axisbelow":True})
ETQ={"brillo":"Brillo","contraste":"Contraste","tamano_lesion":"Tamaño de la lesión","resolucion":"Resolución (equipo)","regiones":"Regiones detectadas","color":"Gris / color"}
def nom(k): return k.split(' ',1)[1] if k[0].isdigit() else k
# Figura 1: sensibilidad por subgrupo con IC
fig,axs=plt.subplots(2,3,figsize=(12,6.2))
for ax,(k,t) in zip(axs.flat,ETQ.items()):
    g=r[k]['grupos']; ks=list(g)
    rec=[g[x]['recall'] for x in ks]; lo=[g[x]['recall_ic'][0] for x in ks]; hi=[g[x]['recall_ic'][1] for x in ks]
    x=np.arange(len(ks))
    ax.bar(x,rec,width=0.55,color=S1)
    ax.errorbar(x,rec,yerr=[np.array(rec)-np.array(lo),np.array(hi)-np.array(rec)],fmt='none',ecolor=T2,capsize=4,lw=1)
    ax.axhline(0.80,color=S2,ls='--',lw=1); ax.text(len(ks)-0.55,0.805,'meta 0.80',color=S2,fontsize=7.5,va='bottom',ha='right')
    ax.axhline(r['global']['recall'],color=T2,ls=':',lw=1)
    for i,v in enumerate(rec): ax.text(i,0.42,f"{v:.2f}\nn+={g[ks[i]]['positivos']}",ha='center',color='white',fontsize=7.5,fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels([nom(s) for s in ks],fontsize=8); ax.set_ylim(0.35,1.05); ax.set_title(t,loc='left')
fig.suptitle("Sensibilidad (recall) por subgrupo · barras = IC 95 % · línea punteada = global 0.87",x=0.01,ha='left',fontsize=10)
fig.tight_layout(); fig.savefig(str(Path(__file__).resolve().parent / 'figuras') + '/fair_recall.png',dpi=160); plt.close(fig)
# Figura 2: tasa de falsas alarmas por tipo de lesión
t=r['por_tipo']; ks=[k for k in t if not k.startswith('Endometrioma')]
f=[t[k]['fpr'] for k in ks]; lo=[t[k]['fpr_ic'][0] for k in ks]; hi=[t[k]['fpr_ic'][1] for k in ks]
orden=np.argsort(f); ks=[ks[i] for i in orden]; f=[f[i] for i in orden]; lo=[lo[i] for i in orden]; hi=[hi[i] for i in orden]
fig,ax=plt.subplots(figsize=(9,3.8))
y=np.arange(len(ks)); ax.barh(y,f,height=0.55,color=S1)
ax.errorbar(f,y,xerr=[np.array(f)-np.array(lo),np.array(hi)-np.array(f)],fmt='none',ecolor=T2,capsize=4,lw=1)
for i,k in enumerate(ks): ax.text(hi[i]+0.005,i,f"{f[i]*100:.1f} %  ({t[k]['fp']} de {t[k]['n']})",va='center',fontsize=8,color=T2)
ax.set_yticks(y); ax.set_yticklabels(ks); ax.set_xlim(0,0.42); ax.axvline(r['global']['fpr'],color=S2,ls='--',lw=1)
ax.text(r['global']['fpr']+0.003,len(ks)-0.4,'global 6.4 %',color=S2,fontsize=7.5)
ax.set_title("Falsas alarmas por tipo de lesión (casos sin endometrioma que recibieron alerta)",loc='left')
ax.set_xlabel("tasa de falsas alarmas (IC 95 %)"); fig.tight_layout(); fig.savefig(str(Path(__file__).resolve().parent / 'figuras') + '/fair_fpr_tipo.png',dpi=160)
print('ok')
