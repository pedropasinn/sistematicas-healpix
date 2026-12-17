"""Resultados pareados dos mapas de exposição no Sul."""
import json
from c3_exposicoes import OUT, E
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t as student

PASTA = OUT/"exposicoes"
FIG = OUT/"figuras"
DESTINOS = ["sul", "decals", "des"]
TITULOS = ["Sul · blocos 8", "DES → DECaLS", "DECaLS → DES"]
MODELOS = ["linear_16", "linear_46", "gam_16", "gam_46", "boost_16", "boost_46"]
CORES = ["#395a94", "#ce551f"]
METODOS = ["Linear", "GAM", "Boosting"]


def ler(nome, n):
    dados = pd.concat([pd.read_csv(PASTA/f"{nome}_{i}.csv") for i in [*range(-1, n), "gam"]])
    assert np.isfinite(dados[dados.i>=0].select_dtypes("number").to_numpy()).all()
    return dados


def jackknife(s, a):
    sem = (s.sum()-s)/(a.sum()-a)
    return float(np.sqrt(len(s)-1)*sem.std(ddof=0))


def razao(x, y):
    r = x.mean()/y.mean()
    return r, (x-r*y).sem()/y.mean()


def comparar_chi(chi):
    chave = ["destino", "modelo", "grupo", "mapa", "bins"]
    p = chi.pivot(index=chave, columns="i", values="chi2")
    assert p.notna().all().all()
    real = p.pop(-1)
    out = pd.DataFrame(dict(real=real, media_nulo=p.mean(axis=1), dp_nulo=p.std(axis=1),
                            max_nulo=p.max(axis=1))).reset_index()
    out.to_csv(PASTA/"mapas.csv", index=False)
    c = chi.groupby(["i", "destino", "modelo", "grupo"]).chi2.sum().unstack()
    return c


def suporte():
    with np.load(OUT/"atributos.npz") as g:
        x, f, r = g["x"], g["fpix"], g["regiao"]
        nomes, d = g["nomes"], g["dobras"]
    registros = []
    for destino in DESTINOS[1:]:
        alvo = r == destino
        limites = np.quantile(x[~alvo & (d != 0)], [.01, .99], axis=0)
        fora = (x[alvo] < limites[0]) | (x[alvo] > limites[1])
        for k, v in enumerate(np.average(fora, weights=f[alvo], axis=0)):
            registros.append(dict(destino=destino, mapa=nomes[k], fracao_fora=v))
    pd.DataFrame(registros).to_csv(PASTA/"suporte.csv", index=False)
    quantis = []
    for destino, modo in zip(DESTINOS, ["b8", "transferencia", "transferencia"]):
        alvo = np.ones(len(r), bool) if destino == "sul" else r == destino
        for pref in ("", "gam_"):
            with np.load(OUT/f"F_{pref}{modo}.npz") as z:
                for k in set(z.files) - {"hpix", "bruto"}:
                    v = E.metodos.normalizar(z[k][alvo], f[alvo])
                    valores = np.percentile(v, [0, 1, 50, 99, 100])
                    quantis.append([destino, k, *valores])
    pd.DataFrame(quantis, columns=["destino", "modelo", "min", "q1", "q50", "q99", "max"]
                 ).sort_values(["destino", "modelo"]).to_csv(PASTA/"faixa_F.csv", index=False)


def resumir(n):
    chi = comparar_chi(ler("chi", n))
    cl = ler("cls", n).set_index(["destino", "modelo", "ell", "i"]).sort_index()
    log = ler("ganho", n).set_index(["destino", "modelo", "i", "bloco"]).sort_index()
    linhas, potencias = [], []
    for reg in DESTINOS:
        for nome in ["bruto"]+MODELOS:
            g = chi.xs((reg, nome), level=("destino", "modelo"))
            a = log.loc[(reg, nome, -1)]
            base = nome.replace("_46", "_16")
            delta = a.log_ganho-log.loc[(reg, base, -1)].log_ganho
            area = a.area*E.hp.nside2pixarea(256, degrees=True)
            info = dict(destino=reg, modelo=nome)
            row = dict(**info, ganho=a.log_ganho.sum(), dif=delta.sum(),
                       ep_dif=jackknife(delta, area)*area.sum(),
                       ganho_nulo=log.loc[(reg, nome)].log_ganho.groupby(level=0).sum().loc[0:].mean())
            for k in ("base", "extras"):
                row[k] = g[k].loc[-1]
                row[k+"_nulo"] = g[k].loc[0:].mean()
                row[k+"_dp"] = g[k].loc[0:].std()
            linhas.append(row)
            for ell in E.BORDAS[:-1]:
                a = cl.loc[(reg, nome, ell)]
                bruto = cl.loc[(reg, "bruto", ell)]
                ref = cl.loc[(reg, base, ell)]
                x, y = a.loc[0:], bruto.loc[0:]
                np.testing.assert_allclose(x.verdade, y.verdade)
                auto, ep = razao(y.auto-x.auto, y.auto)
                cruz, ep_cruz = razao(y.cross-x.cross, y.cross)
                ad, ep_ad = razao(ref.auto.loc[0:]-x.auto, y.auto)
                potencias.append(dict(**info, ell=ell, cl=a.auto[-1], real_removida=1-a.auto[-1]/bruto.auto[-1],
                                      nulo_removida=auto, ep=ep, cross_removida=cruz, ep_cross=ep_cruz,
                                      extra_removida=ad, ep_extra=ep_ad,
                                      sobre_latente=x.auto.mean()/x.verdade.mean()))
    a, b = pd.DataFrame(linhas), pd.DataFrame(potencias)
    a.to_csv(PASTA/"resumo.csv", index=False)
    b.to_csv(PASTA/"potencias.csv", index=False)
    return a, b


def figuras(a, b, n):
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.8), layout="constrained")
    for j, reg in enumerate(DESTINOS):
        dados = a[a.destino == reg].set_index("modelo").loc[MODELOS]
        for linha, k in enumerate(["base", "extras"]):
            ax = axs[linha, j]
            x = np.arange(6)
            ax.bar(x, dados[k], color=CORES*3, width=.68)
            ax.errorbar(x, dados[k+"_nulo"], yerr=dados[k+"_dp"], fmt="o", ms=5,
                        color=".18", markerfacecolor="white", capsize=4)
            if not linha:
                ax.set_title(TITULOS[j], weight="bold", loc="left")
            if not j:
                ax.set_ylabel("χ² nos "+["16 mapas", "30 extras"][linha])
            ax.set_xticks(x, ["Lin. 16", "Lin. 46", "GAM 16", "GAM 46", "B. 16", "B. 46"], fontsize=8)
            ax.grid(axis="y", alpha=.15)
            ax.set_axisbelow(True)
    fig.suptitle("Densidade após o ajuste   •   barras nos dados e pontos nos nulos (média ± 1 DP)",
                 weight="bold")
    fig.savefig(FIG/"exposicoes_chi.png", dpi=155)
    plt.close(fig)

    fig, axs = plt.subplots(3, 3, figsize=(12, 9), layout="constrained", sharex=True)
    for j, reg in enumerate(DESTINOS):
        for i, metodo in enumerate(METODOS):
            ax = axs[i, j]
            for k, m in enumerate(MODELOS[i*2:i*2+2]):
                g = b[(b.destino == reg) & (b.modelo == m)]
                x = np.arange(len(g))+(k-.5)*.16
                ax.errorbar(x, g.nulo_removida*100, yerr=100*g.ep*student.ppf(.975, n-1),
                            color=CORES[k], fmt="o", capsize=3, ms=4, label=m.split("_")[1]+" mapas")
            if not i:
                ax.set_title(TITULOS[j], weight="bold", loc="left")
            if not j:
                ax.set_ylabel(metodo+" · perda (%)")
            ax.axhline(0, color=".4", lw=.9)
            ax.set_xticks(np.arange(len(g)), [f"{l}–{u-1}" for l,u in zip(E.BORDAS, E.BORDAS[1:])],
                          rotation=35, ha="right", fontsize=9)
            ax.grid(axis="y", alpha=.18)
    axs[0,0].legend(frameon=False)
    fig.suptitle(f"Potência removida frente ao nulo bruto   •   {n} céus, intervalos de 95% para a média",
                 weight="bold")
    fig.supxlabel("Multipolos")
    fig.savefig(FIG/"exposicoes_nulos.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    n = len(json.loads((PASTA/"meta.json").read_text())["sementes"])
    a, b = resumir(n)
    suporte()
    figuras(a, b, n)
    print(a.round(2).to_string(index=False))
