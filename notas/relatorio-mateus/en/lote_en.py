"""English version of ../lote.pdf (same data and style), from saidas/lote/tabela.csv.

Usage: .venv/bin/python notas/relatorio-mateus/en/lote_en.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[3]
t = pd.read_csv(RAIZ / "saidas/lote/tabela.csv")
BANDAS = ["2–10", "10–30", "30–80", "80–130", "130–300"]
FAMS = [("limpo", "Clean sky"), ("nao_linear", "Non-linear selection"), ("nao_local", "Non-local selection")]
METS = [("linear", "linear", "#1F4FD8"), ("quadratica", "quadratic", "#6B8FF0"), ("boost", "boosting", "#E0573F")]
GEOS = [("aleatorias", "random pixels", "--"), ("blocos_8", "nside-8 blocks", "-")]

fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
xs = np.arange(len(BANDAS))
for axi, (fam, titulo) in zip(ax, FAMS):
    for met, nome, cor in METS:
        for geo, gnome, ls in GEOS:
            r = t[(t.familia == fam) & (t.metodo == met) & (t.geom == geo)].iloc[0]
            axi.errorbar(xs, [r[f"R {b}"] for b in BANDAS], [r[f"EP {b}"] for b in BANDAS],
                         color=cor, ls=ls, marker="o", ms=3, capsize=2, label=f"{nome}, {gnome}")
    axi.axhline(1, color="k", lw=.8)
    axi.set_xticks(xs, BANDAS, fontsize=8)
    axi.set_title(titulo)
    axi.set_xlabel(r"$\ell$ range")
ax[0].set_ylabel(r"$\langle C_\ell^{\rm corr}\rangle/\langle C_\ell^{\rm clean}\rangle$")
ax[-1].legend(fontsize=6.5, loc="lower right")
fig.tight_layout()
fig.savefig(Path(__file__).with_name("lote_en.pdf"))
