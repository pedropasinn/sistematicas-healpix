"""Figuras de diagnóstico para o relatório C12."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.fnl.rodada12 import OUT,FIG

azul,verde,laranja,cinza="#214866","#008078","#c05228","#5b6672"
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.edgecolor":"#bfc8cf","axes.titleweight":"bold",
                     "axes.titlepad":12,"text.color":"#173347","axes.labelcolor":"#173347",
                     "xtick.color":cinza,"ytick.color":azul,"ytick.major.size":0})


def ler(k):
    return pd.read_csv(OUT/(k+".csv"))


def salvar(fig,nome):
    fig.savefig(FIG/(nome+".png"),dpi=170,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)


def cobertura():
    v=ler("cobertura").query("lote=='reserva'")
    ids=["movel64","movel128","C9","raiz_movel","fixa256","fixa512","raiz512","fixa_sem_baixas"]
    nomes=["Móvel · 64","Móvel · 128","C9 · 256","C9 + raiz","Fixa · 256","Fixa · 512",
           "Fixa · 512 + raiz","Fixa · 512, ℓ ≥ 8"]
    fig,axs=plt.subplots(1,2,figsize=(10,4.5),sharey=True)
    for a,b in zip(axs,[1,4]):
        t=v[v.bins==b].set_index("metodo").loc[ids]
        a.set_title("Bin 1" if b==1 else "Quatro bins",loc="left")
        a.grid(axis="x",color="#e5ebee")
        a.axvline(68,color=cinza,ls="--",lw=1.3)
        y=np.arange(len(t))
        a.hlines(y,100*t.cobertura,100*t.calibrada,color="#bccad3",lw=2)
        for k,c,r in [("cobertura",laranja,"Nominal"),("calibrada",verde,"Calibrada")]:
            a.scatter(100*t[k],y,s=50,label=r,color=c,zorder=3)
        a.set(yticks=y,yticklabels=nomes,ylim=(7.6,-.6),xlim=(30,77),xlabel="Cobertura no nulo (%)")
    axs[1].legend(loc="lower left",frameon=False)
    fig.tight_layout()
    salvar(fig,"cobertura")


def excesso():
    t=ler("excesso").query("fnl==25 and ajuste=='local' and l!=27")
    reg=["total","norte","decals","des","gal_norte","gal_sul"]
    labels=["Total","Norte","DECaLS","DES","Galáctico norte","Galáctico sul"]
    fig,axs=plt.subplots(1,2,figsize=(10,4.5),sharey=True)
    for a,l in zip(axs,(2,5)):
        a.set_title("ℓ de 2 a 4" if l==2 else "ℓ de 5 a 7",loc="left")
        a.axvline(0,color=cinza,lw=1)
        y=np.arange(len(reg))
        a.grid(axis="x",color="#e5ebee")
        for j,(p,m,c,r) in enumerate([(16,"base",azul,"16"),(18,"base",laranja,"18"),
                                      (18,"restrita",verde,"18 com corte")]):
            u=t.query("l==@l and p==@p and mascara==@m").set_index("regiao").loc[reg]
            a.scatter(u.z,y+(j-1)*.19,s=42,label=r,color=c,zorder=4)
        a.set(yticks=y,yticklabels=labels,ylim=(5.6,-.6),xlim=(-1.5,12 if l==2 else 4.6),
              xlabel="Resíduo padronizado em +25")
    axs[0].legend(loc="upper left",bbox_to_anchor=(0,-.17),ncol=3,frameon=False,fontsize=10)
    fig.tight_layout()
    salvar(fig,"regioes")


def nao_linear():
    t=ler("naolinear").query("fnl==0 and bin==0 and cov=='fixa'")
    custo=ler("custos").query("bin==0").set_index("modelo")
    ids=["p18","pares","prof","pares_prof","todos","lei","tanh","mista"]
    nomes=["18 mapas","+ pares C10","+ profundidade","+ ambas","+ 20 quadráticos","+ lei conhecida","+ tanh C10","+ base mista"]
    fig,axs=plt.subplots(1,2,figsize=(11,5),sharey=True,gridspec_kw={"width_ratios":[1.35,1]})
    y=np.arange(len(nomes))
    for j,(q,c,r) in enumerate([("original",azul,"Original"),("distinta",laranja,"Distinta"),
                                ("interacao",verde,"Interação")]):
        u=t[t.familia==q].set_index("modelo").loc[ids]
        axs[0].errorbar(u.delta,y+.20*(j-1),xerr=1.96*u.ep_delta,fmt="o",color=c,label=r,ms=6)
    axs[0].set(yticks=y,yticklabels=nomes,ylim=(len(y)-.4,-.6),xlabel="Deslocamento pareado de f$_{NL}$")
    axs[0].set_title("Seleção em quatro bins",loc="left")
    axs[0].legend(frameon=False,loc="upper left",bbox_to_anchor=(0,-.15),ncol=3,fontsize=10)
    u=custo.loc[ids]*100
    axs[1].errorbar(u.custo,y,xerr=[u.custo-u.q025,u.q975-u.custo],fmt="o",color=azul,ms=6)
    axs[1].set_title("Custo nos limpos",loc="left")
    axs[1].set_xlabel("Variação de σ em relação aos 18 (%)")
    for a in axs:
        a.axvline(0,color=cinza,lw=1,ls="--")
        a.grid(axis="x",color="#e5ebee")
    fig.tight_layout()
    salvar(fig,"naolinear")


if __name__=="__main__":
    cobertura()
    excesso()
    nao_linear()
