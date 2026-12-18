"""Figuras de validação cegas aos dados observados."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from src.fnl.rodada14 import OUT,P
from src.fnl.neyman14 import F

cores=["#1a4c68","#008178","#bd5126","#7d548c"]
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.edgecolor":"#cbd6db","axes.titleweight":"bold",
                     "axes.titlepad":10,"text.color":"#173347","axes.labelcolor":"#173347",
                     "xtick.color":"#5b6672","ytick.color":cores[0],"ytick.major.size":0})


def salvar(fig,k):
    fig.tight_layout()
    fig.savefig(OUT/f"figuras/{k}.png",dpi=170,bbox_inches="tight",pad_inches=.2)
    plt.close(fig)


def neyman(t):
    fig,ax=plt.subplots(1,2,figsize=(11,4.3),gridspec_kw={"width_ratios":[1,1.25]})
    x=np.arange(len(F))
    m=t[t.metodo=="mista"]
    limpo=m[m.familia=="limpo"].sort_values("fnl")
    a=ax[0]
    a.set_title("Mista nos limpos",loc="left")
    a.axhspan(55,80,color="#e4f2ec")
    a.axhline(68,c="#788b91",ls="--",lw=1)
    for k,r,c in [("nominal","Limite 1",cores[2]),("zero","Corte de zero",cores[0]),
                  ("cobertura","Inversão",cores[1])]:
        a.plot(x,100*limpo[k],"o-",label=r,color=c,ms=5)
    a.set(ylim=(0,100),xticks=x,xticklabels=F,xlabel="f$_{NL}$ injetado",ylabel="Cobertura (%)")
    a.legend(frameon=False,loc="upper left",bbox_to_anchor=(-.1,-.22),ncol=3,fontsize=9)
    a=ax[1]
    a.set_title("Cobertura por inversão na mista (%)",loc="left")
    w=m.pivot(index="familia",columns="fnl",values="cobertura").loc[P["familias"]].to_numpy()
    a.imshow(((w>=.55)&(w<=.80)).astype(int),cmap=ListedColormap(["#f7e3d8","#d3ede5"]),
             vmin=0,vmax=1,aspect="auto")
    for (i,j),v in np.ndenumerate(w):
        a.text(j,i,f"{100*v:.1f}".replace(".",","),ha="center",va="center")
    a.set(xticks=x,xticklabels=F,yticks=np.arange(5),yticklabels=["Limpa","Original","Distinta","Interação","Inédita"],
          xlabel="f$_{NL}$ injetado")
    salvar(fig,"inversao")


def vies(t):
    fig,axs=plt.subplots(1,2,figsize=(11,4.6))
    nomes=["16","18","21","Mista","18 regionais","Mista regional"]
    met=P["mapas"][1:]
    for a,fam in zip(axs,["distinta","inedita"]):
        w=t[t.familia==fam].pivot(index="metodo",columns="fnl",values="z").loc[met].to_numpy()
        a.set_title("Respostas distintas" if fam=="distinta" else "Resposta inédita",loc="left")
        a.imshow(np.log1p(np.abs(w)),cmap="Oranges",vmin=0,vmax=np.log1p(6),aspect="auto")
        for (i,j),v in np.ndenumerate(w):
            a.text(j,i,f"{v:.2f}".replace(".",","),ha="center",va="center",
                   color="white" if abs(v)>2.2 else "#162e3d",fontsize=10)
        a.set(xticks=np.arange(6),xticklabels=F,yticks=np.arange(6),yticklabels=nomes,
              xlabel="f$_{NL}$ injetado")
    salvar(fig,"vies")


def seeing():
    tab=pd.read_csv(OUT/"componentes.csv.gz").query("regiao=='des' and l==2")
    z=pd.read_csv(OUT/"transferencia.csv").query("regiao=='des' and l==2 and cenario==calibracao")
    fig,axs=plt.subplots(1,2,figsize=(11,4.6))
    a,b=axs
    a.set_title("Cruzado no DES em ℓ 2–4",loc="left")
    b.set_title("Transferência no DES em ℓ 2–4",loc="left")
    a.axhline(3.44,c="#933f2b",ls="--",label="C12 (+3,44)")
    a.axhline(0,c="#aebabf",lw=1)
    b.axhline(1,c="#aebabf",lw=1)
    x=np.arange(6)
    for j,(nome,label) in enumerate(zip(["limpo","suave","celulas"],["Limpo","Suave","Células"])):
        w=tab[tab.cenario==nome].groupby("fnl").cruz.quantile([.05,.5,.95]).unstack().to_numpy()*1.e5
        a.errorbar(x+(j-1)*.21,w[:,1],yerr=[w[:,1]-w[:,0],w[:,2]-w[:,1]],fmt="o",
                   color=cores[j],ms=4,capsize=3,label=label)
        b.plot(x,z[z.cenario==nome].sort_values("fnl").razao_rmse,"o-",color=cores[j],ms=5,label=label)
    a.set_ylabel("Mediana e percentis 5 e 95 (×10⁻⁵)")
    b.set_ylabel("RMSE após / antes da correção")
    for a in axs:
        a.set(xticks=x,xticklabels=F,xlabel="f$_{NL}$ injetado")
        a.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.2),ncol=4,fontsize=9)
    salvar(fig,"seeing")


if __name__=="__main__":
    tab=pd.read_csv(OUT/"validacao.csv")
    neyman(tab)
    vies(tab)
    seeing()
