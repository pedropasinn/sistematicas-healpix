"""Ajusta a amplitude em NSIDE 32 nos dois lotes e nos dados reais."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "saidas/c2/cache"
CACHE.mkdir(parents=True, exist_ok=True)
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = str(max(1, min(4, int(os.getenv("C2_THREADS", "4")))))
for k in ("TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
    os.environ[k] = str(CACHE)
os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import conjunta_linear as C
from src import vazamento as V


def resumir(d, pasta):
    d[d.familia == "dados"].drop(columns=["i", "cobre"]).to_csv(pasta/"dados.csv", index=False)
    comparacoes = []
    rng = np.random.default_rng(9011)
    for fam in V.FAMILIAS:
        valores = d[d.familia == fam].pivot(index="i", columns="metodo", values="A")
        assert valores.notna().all().all()
        perda = (valores-1)**2
        indices = rng.integers(len(perda), size=(10000, len(perda)))
        for modelo in ("prior16", "projecao", "prior3"):
            for peso in ("peso_pixel", "peso_b8"):
                x, y = perda[modelo].to_numpy(), perda[peso].to_numpy()
                razoes = x[indices].sum(1)/y[indices].sum(1)
                lo, hi = np.quantile(razoes, [.025, .975])
                comparacoes.append(dict(familia=fam, modelo=modelo, peso=peso,
                                        razao_eqm=x.mean()/y.mean(), inf95=lo, sup95=hi))
    pd.DataFrame(comparacoes).to_csv(pasta/"comparacoes.csv", index=False)
    linhas = []
    for (fam, m), grupo in d[d.familia != "dados"].groupby(["familia", "metodo"]):
        ref = "gauss" if fam == "gauss" else "limpo"
        g = grupo.set_index("i")
        limpo = d[(d.familia == ref) & (d.metodo == "sem")].set_index("i").A
        delta = g.A-limpo
        assert delta.notna().all()
        linhas.append(dict(familia=fam, metodo=m, n=len(g), vies=g.A.mean()-1, ep=g.A.sem(),
                           dispersao=g.A.std(), largura=g.largura.mean(), cobertura=g.cobre.mean(),
                           rmse=np.sqrt(((g.A-1)**2).mean()), pareado=delta.mean(),
                           ep_par=delta.sem(), custo=g.largura.mean()/d.loc[
                               (d.familia == ref) & (d.metodo == "sem"), "largura"].mean()-1))
    resumo = pd.DataFrame(linhas)
    resumo.to_csv(pasta/"resumo.csv", index=False)
    fig, axs = plt.subplots(2, 1, figsize=(11, 7), layout="constrained",
                            gridspec_kw=dict(height_ratios=[2, 1]))
    cores = ["#596577", "#0b827c", "#d87827", "#9b4893", "#3652b0", "#ae382f"]
    nomes = ["Sem ajuste", "Projeção", "Prior 16", "Prior 3", "Peso pixel", "Peso bloco 8"]
    for j, (m, cor, nome) in enumerate(zip(d.metodo.unique(), cores, nomes)):
        g = resumo[resumo.metodo == m].set_index("familia").loc[list(V.FAMILIAS)]
        pos = np.arange(len(g))+(j-2.5)*.135
        axs[0].errorbar(pos, g.vies, yerr=1.96*g.ep, fmt="o", ms=4, color=cor, label=nome)
        axs[1].plot(pos, g.largura, "o", color=cor, ms=5)
    axs[0].legend(frameon=False, ncol=3, loc="upper left")
    axs[0].axhline(0, color=".4", lw=.8)
    axs[0].set(ylabel="Viés médio de A", xticks=[])
    axs[1].set(ylabel="Meia largura média", xticks=np.arange(7),
               xticklabels=["Gaussiano", "Limpo", "Linear", "Não linear", "Halo", "Degrau", "Aditiva"])
    for ax in axs:
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("LRG bin 1   /   Amplitude em NSIDE 32     •     barras de 95% para a média",
                 weight="bold")
    fig.savefig(pasta.parent/"figuras"/(pasta.name+".png"), dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quantidade", type=int, default=50)
    ap.add_argument("--inicio", type=int, default=0)
    ap.add_argument("--nome", default="conjunta")
    ap.add_argument("--mocks", type=Path, default=V.MOCKS)
    ap.add_argument("--resumir", action="store_true")
    args = ap.parse_args()
    pasta = V.OUT / args.nome
    pasta.mkdir(parents=True, exist_ok=True)
    (V.OUT/"figuras").mkdir(exist_ok=True)
    if not args.resumir:
        t = V.carregar(args.mocks)
        r = V.rebaixar(t, 32)
        ids = range(args.inicio, args.inicio+args.quantidade)
        for gauss, nome in [(True, "gauss"), (False, "lognormal")]:
            linhas, info = C.ajustar(t, r, ids, args.mocks, gauss)
            pd.DataFrame(linhas).to_csv(pasta/(nome+".csv"), index=False)
            (pasta/(nome+".json")).write_text(json.dumps(info, indent=2))
            print(nome, len(linhas), "ajustes", flush=True)
    resumir(pd.concat([pd.read_csv(pasta/f"{k}.csv") for k in ("gauss", "lognormal")]), pasta)


if __name__ == "__main__":
    main()
