"""Figuras da recuperação, cortes, transferência e perfis reais."""
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from src.fnl import OUT,FAMILIAS,METODOS

AZUL="#285282"
VERDE="#007860"
LARANJA="#b54622"
NOMES=dict(zip(METODOS,["Bruto","Projeção 16","Projeção 18","Comum 16","Comum 18","Pesos 16 + R","Pesos 18 + R"]))
FAM=["Limpo","Linear","Não linear","Halo","Degrau","Aditiva","Seeing suave","Seeing células"]


def salvar(fig,k,t):
    fig.suptitle(t,fontsize=13,weight="bold")
    for ax in fig.axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"figuras"/(k+".png"),dpi=155)
    plt.close(fig)


def cortes(r):
    fig,axs=plt.subplots(2,2,figsize=(13,7.1),layout="constrained")
    for a,ns in enumerate([32,64]):
        for b,nb in enumerate([1,4]):
            ax=axs[a,b]
            t=r.query("ns==@ns and bins==@nb and familia!='aditiva'")
            cols=[m for m in METODOS if m in t.metodo.values]
            g=t.groupby(["metodo","familia"]).passa.sum().unstack()
            mat=g.loc[cols,[v for v in FAMILIAS if v!="aditiva"]].to_numpy()
            ax.imshow(mat,aspect="auto",vmin=0,vmax=3,cmap=ListedColormap(["#a93b21","#e7a478","#f4e1ad","#007560"]))
            for (i,j),v in np.ndenumerate(mat):
                ax.text(j,i,str(v),ha="center",va="center",color="white" if v in [0,3] else "#252525",weight="bold")
            ax.set(yticks=np.arange(len(cols)),yticklabels=[NOMES[m] for m in cols],xticks=range(7),
                   xticklabels=["Limpo","Linear","Não lin.","Halo","Degrau","Suave","Células"],
                   title=f"NSIDE {ns}   •   "+("bin 1" if nb==1 else "quatro bins"))
            ax.tick_params(length=0,labelsize=9)
    salvar(fig,"criterios","Quantas injeções passaram nos três cortes?   •   0 a 3 por família")


def recuperacao(r):
    fig,axs=plt.subplots(2,2,figsize=(12,7.6),layout="constrained")
    for b,nb in enumerate([1,4]):
        for j,v in enumerate(["z","cobertura"]):
            ax=axs[j,b]
            g=r.query("ns==32 and bins==@nb and metodo=='p18'")
            lim=(-.2,.2) if j==0 else (.55,.8)
            ax.axvspan(*lim,color="#d6f1e4")
            for i,(fnl,cor) in enumerate(zip([-25,0,25],[AZUL,VERDE,LARANJA])):
                s=g[g.verdade==fnl].set_index("familia").loc[list(FAMILIAS)]
                err=s.ep/s.sigma if j==0 else np.sqrt(s.cobertura*(1-s.cobertura)/s.n)
                ax.errorbar(s[v],np.arange(len(s))+.21*(i-1),xerr=err,color=cor,fmt="o",ms=4,
                            label=str(fnl),capsize=2,lw=1)
            ax.set(yticks=range(8),yticklabels=FAM,xlabel="Viés / dispersão" if not j else "Cobertura de 68%")
            ax.invert_yaxis()
            ax.grid(axis="x",alpha=.2)
            if not j:
                ax.set_title("Bin 1" if nb==1 else "Quatro bins")
            else:
                ax.set_xlim(0,1)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    salvar(fig,"recuperacao","Projeção 18 por bin em NSIDE 32   •   barras de 1 EP e faixas de aceitação")


def transferencia():
    g=pd.read_csv(OUT/"transferencia.csv").query("i==j and ns==32")
    fig,axs=plt.subplots(1,2,figsize=(10,4.4),layout="constrained",sharey=True)
    for ax,k in zip(axs,[1,4]):
        for m,ls in [("peso16",":"),("peso18","-")]:
            for fnl,c in zip([-25,0,25],[AZUL,VERDE,LARANJA]):
                s=g.query("metodo==@m and i==@k and f==@fnl")
                ax.plot(np.sqrt(s.lmin*s.lmax),s.R,ls+"o",color=c,ms=3,label=f"{m[4:]} • {fnl}")
        ax.axhline(1,lw=.8,color=".5")
        ax.set(title=f"Bin {k}",xticks=[3,6,10,20,40,60],xscale="log",xlabel="Multipolo")
        ax.set_xticks([3,6,10,20,40,60],[3,6,10,20,40,60])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.grid(alpha=.13)
    axs[0].set_ylabel("Transferência de potência R")
    fig.legend(*axs[0].get_legend_handles_labels(),loc="outside lower center",ncol=6,frameon=False)
    salvar(fig,"transferencia","Calibração independente em NSIDE 32   •   mapas e f_NL injetado")


def dados():
    g=pd.read_csv(OUT/"dados.csv")
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.4),layout="constrained")
    with np.load(OUT/"perfis.npz") as h:
        for ax,nb in zip(axs,[1,4]):
            for m,c in zip(["p16","p18","peso18"],[AZUL,VERDE,LARANJA]):
                ax.plot(h["grade"],h[f"32_{m}_{nb}"][:,0],label=NOMES[m],color=c)
            ax.axvspan(-25,25,color=".92",zorder=-1)
            ax.axhline(1,color=".4",lw=.8,ls="--")
            ax.set(title="Bin 1" if nb==1 else "Quatro bins",xlabel="f_NL",ylim=(-.2,12),xlim=(-120,120))
    axs[0].set_ylabel("Δ (−2 ln L) perfilado")
    fig.legend(*axs[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    titulo="Dados reais" if g.aprovado.all() else "Diagnóstico dos dados reais"
    salvar(fig,"perfis",titulo+"   •   NSIDE 32   •   cinza delimita a calibração")


if __name__=="__main__":
    r=pd.read_csv(OUT/"criterios.csv")
    cortes(r)
    recuperacao(r)
    transferencia()
    dados()
