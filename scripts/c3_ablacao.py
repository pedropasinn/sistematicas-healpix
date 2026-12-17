"""Teste exploratório dos dois quantis de seeing destacados após a comparação."""
from c3_exposicoes import OUT, E
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

pasta = OUT/"exposicoes"


def main():
    meta = json.loads((pasta/"meta.json").read_text())
    t = E.carregar()
    sel = [t["nomes"].index("seeing_q10_"+b) for b in "rz"]
    s = {**t, "x":t["x"][:, list(range(16))+sel]}
    seq = [-1]+meta["sementes"]
    y = [t["n"]]
    for i in seq[1:]:
        with np.load(E.MOCKS/f"mock_{i:04d}.npz") as z:
            y.append(z["n_limpo"][t["mask"]])
    y = np.column_stack(y)
    registros = []
    for modo in ("b8", "transferencia"):
        p = E.gam_lote(s, y, modo, 18)
        for reg in (["sul"] if modo == "b8" else ["decals", "des"]):
            m = np.ones(len(p), bool) if reg == "sul" else t["regiao"] == reg
            bins = E.grupos(t["x"][m], t["f"][m])
            for j, i in enumerate(seq):
                with np.load(pasta.parent/f"F_gam_{modo}.npz") as z:
                    if i == -1:
                        modelos = {"bruto": np.ones(len(p)), "gam_16":z["gam_16"],
                                   "gam_18":p[:, j], "gam_46":z["gam_46"]}
                d = None
                if i != -1:
                    with np.load(E.MOCKS/f"mock_{i:04d}.npz") as z:
                        d = z["delta"][t["mask"]].astype(float)
                    modelos = {"bruto":np.ones(len(p)), "gam_18":p[:, j]}
                a,b,c = [pd.DataFrame(x) for x in E.avaliar(t, i, reg, bins, y[:,j], d, modelos)]
                for k in modelos:
                    auto = a[a.modelo==k].auto.to_numpy()
                    registros.append(dict(destino=reg, modelo=k, i=i,
                        base=b[(b.grupo=="base")&(b.modelo==k)].chi2.sum(),
                        extras=b[(b.grupo=="extras")&(b.modelo==k)].chi2.sum(),
                        ganho=c[c.modelo==k].log_ganho.sum(), baixo=auto[0], medio=auto[4]))
                if i == -1 and reg == "sul":
                    curvas(t, modelos, sel)
    pd.DataFrame(registros).to_csv(pasta/"ablacao.csv", index=False)


def curvas(t, modelos, sel):
    fig, axs = plt.subplots(1,2,figsize=(10,4.1),layout="constrained", sharey=True)
    linhas = []
    f, n = t["f"], t["n"]
    for ax, k in zip(axs, sel):
        x = t["x"][:,k]
        g, area = E.grupos(x[:,None], f)[0]
        cen = np.bincount(g, f*x)/area
        ax.axhline(1, color=".6", lw=.8)
        for (nome, pred), cor in zip(modelos.items(), ["#6c737c", "#395a94", "#198059", "#ce551f"]):
            a = np.bincount(g,n/pred)/area/((n/pred).sum()/f.sum())
            ax.plot(cen, a, "o-", color=cor, ms=4, label=nome.replace("gam_", "GAM "))
            for l, v in zip(cen,a):
                linhas.append(dict(mapa=t["nomes"][k], modelo=nome, centro=l, densidade=v))
        ax.set_xlabel("Percentil 10 de seeing em "+t["nomes"][k][-1]+" (arcsec)")
        ax.grid(axis="y",alpha=.2)
    axs[0].set_ylabel("Densidade relativa no Sul")
    axs[-1].legend(frameon=False, fontsize=9)
    fig.suptitle("Tendências residuais em blocos 8   •   LRG Main, bin 1", weight="bold")
    fig.savefig(OUT/"figuras/seeing.png", dpi=160)
    pd.DataFrame(linhas).to_csv(pasta/"curvas_seeing.csv", index=False)


if __name__ == "__main__":
    main()
