from src.seeing import OUT, FIG
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

azul, ocre, verde = "#305781", "#bb4825", "#007d68"


def ler(k):
    return pd.read_csv(OUT/(k+".csv"))


def salvar(fig,nome,titulo):
    fig.suptitle(titulo,weight="bold",fontsize=13)
    for ax in fig.axes:
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="x",alpha=.17)
        ax.set_axisbelow(True)
    fig.savefig(FIG/(nome+".png"),dpi=155)
    plt.close(fig)


def validacao():
    fig,axes = plt.subplots(1,3,figsize=(13,4.6),layout="constrained")
    a = ler("ranking").head(5).iloc[::-1]
    ax=axes[0]
    nomes = [k.replace("seeing_q","P").replace("_"," ") for k in a.a+" + "+a.b]
    ax.barh(nomes,a.ganho,color=[azul]*4+[ocre],height=.65)
    ax.set(xlabel="Ganho de log-verossimilhança",title="Desenvolvimento • cinco melhores")
    for i,v in enumerate(a.ganho):
        ax.text(v-35,i,str(round(v)),ha="right",va="center",color="white")
    d=ler("projecao")
    for a,area in zip(axes[1:],("todos","sul")):
        g=d[d.area==area].pivot(index=["familia","i"],columns="metodo",values="A")
        dif=1000*(g[18]-g[16])
        for j,fam in enumerate(["gauss","limpo","linear","nao_linear","nao_local","degrau","aditiva"]):
            v=dif.loc[fam]
            a.scatter(v,j+np.linspace(-.16,.16,len(v)),s=9,alpha=.36,color=azul,edgecolors="none")
            a.scatter(v.mean(),j,marker="D",color=verde,s=25)
        a.axvline(dif.loc[("dados",-1)],color=ocre,lw=2,label="Dados")
        a.axvline(0,color=".5",lw=.6)
        a.set(yticks=range(7),yticklabels=["Gaussiano","Limpo","Linear","Não linear","Halo","Degrau","Aditiva"],
              xlabel="1.000 × (Â₁₈ − Â₁₆)",title="Área completa" if area=="todos" else "Sul")
        a.invert_yaxis()
        a.legend(frameon=False,loc="upper left")
    salvar(fig,"validacao","Escolha dos dois mapas e deslocamento pareado de amplitude   •   50 céus por família")


def injecao():
    fig,axs=plt.subplots(1,3,figsize=(12.3,4.4),layout="constrained")
    d=ler("curvas_injecao").query("banda=='z'")
    for ax,k,tit,fac in zip(axs,["rho","fraca"],["Densidade relativa","Fração fraca (%)"],[1,100]):
        for nome,cor,l,est in [("dados",azul,"Dados","o-"),("suave",ocre,"Injeção suave","s--")]:
            g=d.query("modelo==@nome and (i>=0 or modelo=='dados')").groupby("q")[k]
            ax.errorbar(np.arange(1,6),fac*g.mean(),yerr=None if nome=="dados" else fac*g.sem(),
                        fmt=est,ms=5,color=cor,label=l,capsize=3)
        ax.set(title=tit,xticks=np.arange(1,6),xlabel="Quintil do P10 de seeing em z")
    axs[0].legend(frameon=False)
    ax=axs[2]
    d=ler("resumo_injecao").query("area=='todos'")
    for j,(fam,cor,label) in enumerate(zip(["limpo","suave","celulas"],[azul,verde,ocre],
                                           ["Limpo","Suave","Células"])):
        g=d.query("familia==@fam").set_index("metodo").loc[["0","16","18","gam18"]]
        ax.errorbar(g.contra_bruto*1000,np.arange(4)+.19*(j-1),xerr=1000*g.ep_bruto,
                    fmt="o",ms=5,capsize=3,color=cor,label=label)
    ax.axvline(0,color=".4",lw=.7)
    ax.set(yticks=range(4),yticklabels=["Bruto","Projeção 16","Projeção 18","GAM 18"],
           xlabel="1.000 × ΔÂ frente ao limpo bruto",title="Área completa • média ± EP")
    ax.invert_yaxis()
    ax.legend(frameon=False,fontsize=9,loc="lower right")
    salvar(fig,"injecao","Seleção injetada no Sul   •   curvas médias de 50 céus e resposta da amplitude")


def regiao():
    d=ler("regioes").query("modo=='blocos' and ((destino=='norte' and p==16) or (destino!='norte' and p==18))")
    fig,axs=plt.subplots(1,2,figsize=(10,4.4),layout="constrained",sharey=True)
    for j,(nome,cor) in enumerate(zip(["norte","decals","des"],[azul,verde,ocre])):
        a=d[d.destino==nome].set_index("prior").loc[["comum","estreito","hier","largo","separado"]]
        for ax,k,ep,fac in zip(axs,["dif_comum","perda"],["ep_dif","ep_perda"],[1,100]):
            ax.errorbar(fac*a[k],np.arange(5)+.20*(j-1),xerr=fac*a[ep],fmt="o",color=cor,ms=4,
                        capsize=2,label=["Norte 16","DECaLS 18","DES 18"][j])
    axs[0].set(yticks=range(5),yticklabels=["Comum","τ = 0,003","τ = 0,01","τ = 0,03","Separado"],
               xlabel="Ganho de pontuação frente ao ajuste comum")
    axs[0].invert_yaxis()
    axs[0].legend(frameon=False,loc="upper right")
    axs[1].set_xlabel("Potência removida nos nulos de ℓ = 2–9 (%)")
    salvar(fig,"regioes","Treino com as três regiões   •   blocos 8   •   barras de 1 EP")


def espectro():
    d=ler("termos").query("ell>=2")
    fig,axs=plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
    for ax,k,titulo in zip(axs,["fracao","completo"],["Só fração fraca","Distribuição completa"]):
        for pref,cor,nome in zip(["principal","foto"],[azul,ocre],["Photo-z e dispersão","Só photo-z"]):
            col=pref+"_"+k
            y=d[col]/d.base*1e6
            ep=d[col+"_ep"]/d.base*1e6
            ax.plot(d.ell,y,color=cor,label=nome)
            ax.fill_between(d.ell,y-ep,y+ep,color=cor,alpha=.14)
        ax.axhline(0,lw=.6,color=".5")
        ax.set(xscale="log",xlabel="Multipolo",ylabel="Δ pseudo-Cℓ / sinal (partes por milhão)",
               xticks=[2,5,10,30,100,200],xticklabels=[2,5,10,30,100,200],title=titulo)
    axs[1].legend(frameon=False,fontsize=9,loc="lower right")
    salvar(fig,"espectro","Sul   •   resposta da janela de redshift por escala   •   faixas de 1 EP")


if __name__=="__main__":
    validacao()
    injecao()
    regiao()
    espectro()
