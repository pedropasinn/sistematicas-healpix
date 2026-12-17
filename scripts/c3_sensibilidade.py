"""Testa outros cortes de brilho e examina a mistura após pesos por pixel."""
from c3_populacao import OUT, PASTA, P
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    t = P.pixelizacao()
    c = P.ler_catalogo(t)
    mascara = np.isfinite(t["x"]["seeing_q10_r"])
    sel = mascara[c["pix"]]
    limiares = np.quantile(c["z"], [.35, .5, .65])
    obj = np.cumsum(mascara)[c["pix"][sel]]-1
    mag = c["z"][sel]
    a = t["area"][mascara]
    pai = np.unique(t["pai"][mascara], return_inverse=True)[1]
    pesos = {"bruto":np.ones(len(a))}
    for arq, nomes in [("F_b8", ["boost_16", "boost_46"]), ("F_gam_b8", ["gam_16", "gam_46"])]:
        with np.load(OUT/f"{arq}.npz") as z:
            np.testing.assert_array_equal(t["hpix"][mascara], z["hpix"])
            for k in nomes:
                pesos[k] = 1/z[k]
    tabela = np.genfromtxt(P.NZ, names=True)
    z = (tabela["zmin"]+tabela["zmax"])/2
    cel, cond, _, _ = P.calibrar({k:v[sel] for k,v in c.items()}, z, tabela["bin_1_south"])
    kernel = P.kernel_limber(z, (100,))
    linhas, projecoes = [], []
    brilhantes = [np.bincount(obj, weights=(mag<corte), minlength=len(a)) for corte in limiares]
    for nome in P.MAPAS+P.VISITAS:
        g, _ = P.quintis(t["x"][nome][mascara], a)
        area = P.matriz(pai,g,a)
        for modelo, w in pesos.items():
            n = P.matriz(pai, g, w*t["n"][mascara])
            r, _, _ = P.impacto(cel, cond, pai[obj], g[obj], area, z, kernel, pesos_obj=w[obj])
            projecoes.append(dict(mapa=nome, modelo=modelo, ell=100,
                                  **{k:np.asarray(v).item() for k,v in r.items()}))
            for corte, h in zip(limiares, brilhantes):
                cont = P.matriz(pai, g, w*h)
                linhas.append(dict(mapa=nome, modelo=modelo, corte=corte, **P.decompor(n,cont,area)))
    dados = pd.DataFrame(linhas)
    dados.to_csv(PASTA/"sensibilidade.csv", index=False)
    pd.DataFrame(projecoes).to_csv(PASTA/"impacto_pesos.csv", index=False)
    figura(dados)


def figura(dados):
    g = dados[(dados.corte == dados.corte.median()) & (dados.mapa == "seeing_q10_z")]
    g = g.set_index("modelo").loc[["bruto", "gam_16", "gam_46", "boost_16", "boost_46"]]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, layout="constrained")
    cores = ["#606b74", "#385882", "#c75128", "#385882", "#c75128"]
    for ax, coluna, titulo, unidade in zip(axs, ["log_dens", "delta_frac_fra"],
            ["Densidade total", "Fração abaixo do brilho mediano"],
            ["100 × log(densidade Q5 / Q1)", "Q5 − Q1 (pontos percentuais)"]):
        ax.axvline(0, color=".5", lw=.8)
        for i, (_, r) in enumerate(g.iterrows()):
            ax.errorbar(100*r[coluna], i, xerr=100*r["ep_"+coluna], color=cores[i],
                        fmt="o", markersize=7, capsize=3)
        ax.set(title=titulo, xlabel=unidade, yticks=range(5),
               yticklabels=["Sem peso", "GAM 16", "GAM 46", "Boosting 16", "Boosting 46"])
        ax.grid(axis="y", alpha=.16)
        ax.margins(x=.09, y=.15)
    axs[0].invert_yaxis()
    fig.suptitle("Sul   •   extremos do percentil 10 de seeing em z   •   barras de 1 EP", weight="bold")
    fig.savefig(OUT/"figuras/pesos_composicao.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
