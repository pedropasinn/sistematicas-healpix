"""Síntese dos diagnósticos das rodadas C10 e C13."""
from c13_ambiente import OUT
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titlepad":10,"axes.titleweight":"bold"})
fig,pan = plt.subplots(2,2,figsize=(13.5,8.5))
a,b,c,d = pan.ravel()
r = pd.read_csv(OUT/"resumo.csv")
az,verm,verde = "#155777","#b84324","#287353"
s = r.query("familia=='replica' and metodo=='mapas'").set_index("tipo").loc[
    ["sem_I","antigo","so_nulos","nulos_ativos","integral"]]
for j,(k,nome,cor) in enumerate([("auto_2","Auto",az),("cross_2","Cruzado",verm)]):
    a.errorbar(s[k]-1,np.arange(5)+(j-.5)*.24,xerr=s["ep_"+k],label=nome,
               fmt="o",color=cor,capsize=2,lw=1.25,ms=5)
a.axvline(0,color="0.3",lw=.7)
a.invert_yaxis()
a.set_yticks(range(5),["Sem I","I antigo","I nos limpos","Por ativação","I integral"])
a.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.15))
a.xaxis.set_major_formatter(PercentFormatter(1,decimals=1))
a.set_title("Interação de 5%  ·  só mapas em ℓ 2–9",loc="left")
s = r.query("tipo=='integral'").set_index(["metodo","familia"])
fams = ["nulo","prior","pares","replica","baixo","fora"]
for j,(m,nome,cor) in enumerate([("mapas","Só mapas",az),("regional","Com harmônicos",verde)]):
    v = s.loc[m].loc[fams]
    b.barh(np.arange(len(fams))+(j-.5)*.36,v.rms,xerr=v.ep_rms,height=.33,label=nome,color=cor,
           error_kw=dict(ecolor="#222222",lw=1))
b.set_yticks(range(len(fams)),["Limpo","Prior","Outros pares","Poeira × seeing","Modos baixos","Ortogonal"])
b.invert_yaxis()
b.xaxis.set_major_formatter(PercentFormatter(1,decimals=1))
b.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.15))
b.set_title("Erro relativo de F  ·  RMS médio por céu",loc="left")
v = s.loc["regional"].loc[fams]
for j,(k,nome,cor) in enumerate([("auto_2","Auto",az),("cross_2","Cruzado",verm)]):
    c.errorbar(v[k]-1,np.arange(len(fams))+(j-.5)*.24,xerr=v["ep_"+k],label=nome,
               fmt="o",color=cor,capsize=2,lw=1.25,ms=5)
c.set_yticks(range(len(fams)),["Limpo","Prior","Outros pares","Poeira × seeing","Modos baixos","Ortogonal"])
c.invert_yaxis()
c.axvline(0,color="0.3",lw=.7)
c.xaxis.set_major_formatter(PercentFormatter(1,decimals=1))
c.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.15))
c.set_title("Base regional e I integral  ·  desvio em ℓ 2–9",loc="left")
g = pd.read_csv(OUT/"piloto.csv").query("familia=='nao_linear'")
for j,(geom,nome,cor) in enumerate([("aleatorias","Pixels",az),("blocos_8","Blocos 8",verde)]):
    u = g[g.geom==geom].iloc[0]
    q = pd.read_csv(OUT/f"transporte_{geom}.csv").query("familia=='nao_linear'").iloc[0]
    d.plot([u.original,u.invertido,q.delta],np.arange(3)+(j-.5)*.20,"o",
           label=nome,color=cor,ms=6)
    d.errorbar(q.delta,2+(j-.5)*.20,xerr=q.sup-q.delta,color=cor,capsize=3,lw=1.2)
novo = pd.read_csv(OUT/"transporte_novo.csv").query("familia=='nao_linear'").iloc[0]
d.errorbar(novo.delta,3,xerr=novo.sup-novo.delta,color=az,capsize=3,fmt="o",ms=6)
d.set_yticks(range(4),["Original","Metades trocadas","Simétrico · 160","Simétrico · 1.280"])
d.invert_yaxis()
d.set_xlim(0,.35)
d.axvspan(0,.2,color="#eaf4eb",zorder=-3)
d.axvline(.2,color="0.3",lw=.7)
d.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.15))
d.set_title("Quadrática + I  ·  não linear em σ de referência",loc="left")
fig.subplots_adjust(left=.14,right=.97,bottom=.145,top=.91,wspace=.46,hspace=.6)
fig.text(.14,.027,"NSIDE 64 nos três painéis de seleção, com barras de 1 EP.  NSIDE 256 na quadrática, com faixa simultânea de 95% no teste simétrico.",fontsize=9)
fig.savefig(OUT/"selecao.png",dpi=155)
