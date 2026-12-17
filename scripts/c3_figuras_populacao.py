"""Figuras da composição observada e da projeção em redshift."""
from c3_populacao import PASTA, OUT
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

FIG = OUT/"figuras"
MAPAS = ["GALDEPTH_Z", "PSFSIZE_Z", "EBV", "seeing_q10_z"]
TIT = ["Profundidade z", "Seeing z do coadd", "E(B−V)", "Seeing z das visitas · P10"]
CORES = ["#1e607d", "#d67d35", "#1f805e"]


def composicao():
    df = pd.read_csv(PASTA/"distribuicoes.csv")
    q = pd.read_csv(PASTA/"quintis.csv")
    fig, axs = plt.subplots(3, 4, figsize=(13,8), layout="constrained", sharex=True, sharey="row")
    for j, mapa in enumerate(MAPAS):
        for k, reg in enumerate(["sul", "decals", "des"]):
            m = q[(q.regiao==reg)&(q.mapa==mapa)]
            kwargs = dict(color=CORES[k], marker="o", ms=3.5, lw=1.5, label=["Sul","DECaLS","DES"][k])
            axs[0,j].plot(m.q, m.densidade/np.average(m.densidade, weights=m.area), **kwargs)
            for i, campo in enumerate(["photoz", "z"], 1):
                g = df[(df.regiao==reg)&(df.mapa==mapa)&(df.campo==campo)]
                axs[i,j].errorbar(g.q, g.media, yerr=g.ep, capsize=2, **kwargs)
        axs[0,j].set_title(TIT[j], weight="bold", fontsize=11)
        axs[0,j].axhline(1, color=".4", lw=.6)
        for ax in axs[:,j]:
            ax.set_xticks(range(1,6), [f"Q{i}" for i in range(1,6)])
            ax.grid(axis="y", alpha=.2)
    for ax, nome in zip(axs[:,0], ["Densidade relativa", "Média do photo-z", "Magnitude z média"]):
        ax.set_ylabel(nome)
    fig.legend(*axs[0,0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
    fig.supxlabel("Quintis de área em cada região, em ordem crescente   •   barras de 1 EP por blocos", fontsize=11)
    fig.savefig(FIG/"populacao.png", dpi=165)
    plt.close(fig)


def redshift():
    s = pd.read_csv(PASTA/"impacto.csv")
    d = pd.read_csv(PASTA/"nz.csv")
    fig, axs = plt.subplots(2, 4, figsize=(13,6), layout="constrained", sharey="row")
    for j, mapa in enumerate(MAPAS):
        a = d[(d.regiao=="sul") & (d.mapa==mapa) & (d.calibracao=="com_sigma")]
        for q, cor in zip([1,5], CORES):
            g = a[a.q==q]
            axs[0,j].plot(g.z,g.massa/.02, label="Q"+str(q), color=cor)
        axs[0,j].set_title(TIT[j], weight="bold", fontsize=11)
        axs[0,j].set(xlim=(.25,.72), xlabel="Redshift")
        v = s[(s.regiao=="sul") & (s.mapa==mapa) & (s.ell==100)]
        for tipo, label, cor in zip(["so_photoz", "com_sigma"], ["Photo-z","Photo-z e dispersão"], [CORES[1], CORES[0]]):
            z = v[v.calibracao==tipo].iloc[0]
            axs[1,j].plot(range(1,6), [z[f"rel_q{k}"]*100 for k in range(1,6)],
                          color=cor, marker="o", label=label)
        axs[1,j].axhline(0,color=".4",lw=.7)
        axs[1,j].set_xticks(range(1,6), [f"Q{i}" for i in range(1,6)])
        for ax in axs[:,j]:
            ax.grid(axis="y",alpha=.2)
    axs[0,0].set_ylabel("n(z) normalizado")
    axs[1,0].set_ylabel("Variação local de C₁₀₀ (%)")
    axs[0,0].legend(frameon=False)
    fig.legend(*axs[1,0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("Sul   •   projeção com viés fixo e n(z) calibrado", weight="bold")
    fig.savefig(FIG/"impacto.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    composicao()
    redshift()
