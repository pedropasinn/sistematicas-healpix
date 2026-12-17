"""Resumo visual do controle de dependência e da extrapolação."""
from c7_ambiente import OUT
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

cores = ["#485164", "#008578", "#bd5422", "#905698"]
fig, (a,b,c) = plt.subplots(1,3,figsize=(13.5,4.7),gridspec_kw=dict(width_ratios=[1.35,1,1]))
ordem = ["linear","nao_linear","nao_local","degrau","aditiva"]
for j,(nome,leg) in enumerate(zip(["H","cf5","gls","invariante"],
                                 ["Original", "5 partes", "GLS", "Invariância"])):
    s = pd.read_csv(OUT/f"{nome}_resumo.csv").set_index("familia").loc[ordem]
    a.errorbar(s.proprio_outro, np.arange(5)+.18*(j-1.5), xerr=s.ep_proprio_outro,
               color=cores[j], fmt="o", ms=4, label=leg, capsize=2)
a.set_yticks(range(5),["Linear","Não linear","Halo","Degrau","Aditiva"])
a.invert_yaxis()
a.axvline(0, color="k",lw=.6)
a.legend(loc="lower left", fontsize=9, frameon=False)
a.set_xlabel("Próprio − outro (σ de referência)")
a.set_title("Origem dos pesos")
for j,(nome,leg) in enumerate(zip(["H","P10"],["Base original","Com P10"])):
    s = pd.read_csv(OUT/f"{nome}_resposta.csv").set_index("familia")
    g = s.loc[["visitas","int3","int5","fora"]]
    b.barh(np.arange(4)+.18*(j-.5)*2,100*g.rms,height=.32,label=leg,color=cores[j])
b.set_yticks(range(4),["P10","Interação 3%","Interação 5%","Ortogonal"])
b.invert_yaxis()
b.set_xlabel("RMS relativo de F (%)")
b.set_title("Mudança da base")
b.legend(loc="upper right",frameon=False,fontsize=9)
s = s.loc[["reserva","int1","int3","int5"]]
for j,(k,leg) in enumerate(zip(["antes","depois"],["P10","P10 + I"])):
    c.errorbar(s["desloc_"+k], np.arange(4)+.18*(j-.5), xerr=s["ep_"+k], color=cores[j+1],
               fmt="o", ms=5, capsize=2,label=leg)
c.set_yticks(range(4),["Reserva","1%","3%","5%"])
c.invert_yaxis()
c.axvspan(-.2,.2,color="#e3f0ee")
c.set_xlabel("ΔA pareado (σ de referência)")
c.set_title("Calibração e interações")
c.legend(loc="upper right",frameon=False, fontsize=9)
for ax in (a,b,c):
    ax.grid(axis="x",alpha=.15)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.title.set_fontweight("bold")
fig.subplots_adjust(left=.085,right=.98,bottom=.22,top=.88,wspace=.5)
fig.text(.085,.035,"NSIDE 64    ·    50 céus por teste e 256 na reserva    ·    barras de erro de 1 EP",fontsize=10)
fig.savefig(OUT/"diagnostico.png",dpi=150)
