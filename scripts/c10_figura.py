"""Leitura conjunta das transferências, do deslocamento e da expansão."""
from c10_ambiente import OUT
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
rot = {"linear":"Linear","quadratica":"Quadrática","boost":"Boosting*"}
cores = ["#246584","#b14b29","#387758"]
formas = {"aleatorias":"Pixels","blocos_8":"Blocos 8"}
fig, ax = plt.subplots(2,2,figsize=(13,8.2))
a,b,c,d = ax.ravel()
curvas = pd.read_csv(OUT/"curvas.csv").query("tipo=='R' and calibrador=='limpo'")
p = pd.read_csv(OUT/"placar_pesos.csv").query("modo=='diagonal'")
for i,(met,nome) in enumerate(rot.items()):
    for j,(geo,forma) in enumerate(formas.items()):
        g = curvas[(curvas.metodo==met)&(curvas.geom==geo)]
        a.errorbar(g.ell,g.valor,yerr=g.ep,fmt=["o-","s--"][j],ms=3.2,lw=1.2,color=cores[i],
                   label=nome+" · "+forma)
a.set_xscale("log")
a.set_xticks([2,4,8,15,30,80,200],["2","4","8","15","30","80","200"])
a.set_xlabel("Primeiro ℓ da banda")
a.axhline(1,color="#333333",lw=.7)
a.legend(frameon=False,loc="lower right",fontsize=8.5,ncol=2)
a.set_title("Transferência nos nulos em 256",loc="left",weight="bold")
b.axvspan(-.2,.2,color="#e0efe9")
for j,(fam,leg) in enumerate(zip(["limpo","nao_linear","nao_local"],["Limpo","Não linear","Halo"])):
    g = p[p.familia==fam]
    b.errorbar(g.delta,np.arange(6)+(j-1)*.21,xerr=g.ep,fmt="o",ms=4,lw=1.2,capsize=2,
               label=leg,color=cores[j])
b.set_yticks(range(6),[x+" · "+y for x in rot.values() for y in formas.values()])
b.invert_yaxis()
b.axvline(0,lw=.6,color="#555555")
b.set_xlabel("Δ pareado / σ do limpo")
b.legend(frameon=False,loc="lower right",fontsize=9)
b.set_title("Potência após I em ℓ 2–9",loc="left",weight="bold")
r = pd.read_csv(OUT/"detector.csv")
for j,(met,leg) in enumerate(zip(["cf5","mapas","espacial"],["CF5","Mapas e pares","Com frequências de RA"])):
    g = r[r.metodo==met].set_index("familia").loc[["int5","fora"]]
    c.barh(np.arange(2)+(j-1)*.22,g.rms*100,height=.19,label=leg,color=cores[j])
c.set_yticks(range(2),["Interação 5%","Ortogonal 5%"])
c.invert_yaxis()
c.set_xlabel("RMS relativo de F (%)")
c.legend(loc="upper center",bbox_to_anchor=(.5,-.21),ncol=3,frameon=False,fontsize=9)
c.set_title("Crescimento da base em 64",loc="left",weight="bold")
v = r[r.familia=="int5"].set_index("metodo").loc[["cf5","mapas"]]
for j,(tag,leg) in enumerate(zip(["H","I"],["Antes de I","Com I da rodada 7"])):
    d.errorbar(v["auto_2_"+tag],np.arange(2)+(j-.5)*.18,xerr=v["ep_auto_2_"+tag],
               color=cores[j],label=leg,fmt="o",ms=6,capsize=3)
d.set_ylim(1.48,-.48)
d.axvline(1,color="#555555",lw=.8)
d.set_yticks([0,1],["CF5","Com detector"])
d.set_xlabel("Auto / limpo em ℓ 2–9")
d.legend(loc="center right",frameon=False,fontsize=9)
d.set_title("Interação de 5% e calibração antiga",loc="left",weight="bold")
for z in ax.ravel():
    z.grid(axis="x",alpha=.17)
    z.tick_params(length=0,pad=6)
fig.subplots_adjust(left=.11,right=.98,top=.94,bottom=.18,hspace=.54,wspace=.49)
fig.text(.075,.023,"* Boosting parcial nas duas geometrias. Barras de erro de 1 EP. A faixa verde marca ±0,2 σ, sem o teste simultâneo.",fontsize=9)
fig.savefig(OUT/"transferencia.png",dpi=140)
