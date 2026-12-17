"""Agrega os JSONs do lote de céus (rodar_mocks_metodos / rodar_grafo).

Para cada família × método × geometria e cada banda de ℓ:
  R_mit    = ⟨C_mit⟩ / ⟨C_limpo⟩        (1 = recuperou a potência do céu limpo)
  R_orac   = ⟨C_oráculo⟩ / ⟨C_limpo⟩    (limite com o F verdadeiro)
  EP pelo método delta pareado entre céus.
Também erro_F e χ² médios. Saídas em saidas/lote/: tabela.csv, resumo.md e figura.png.

Uso: python scripts/agregar_lote.py --entrada saidas/lote/json
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

BORDAS = [2, 4, 6, 8, 10, 15, 20, 30, 50, 80, 130, 200, 300]
BANDAS = {"2–10": (0, 4), "10–30": (4, 7), "30–80": (7, 9), "80–130": (9, 10), "130–300": (10, 12)}


def razao(x, y):
    """⟨x⟩/⟨y⟩ com EP pareado (método delta)."""
    n = len(x)
    r = x.mean() / y.mean()
    ep = np.std(x - r * y, ddof=1) / (np.sqrt(n) * y.mean()) if n > 1 else np.nan
    return r, ep


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--entrada", default="saidas/lote/json")
    a.add_argument("--saida", default="saidas/lote")
    a = a.parse_args()
    linhas = []
    for f in glob.glob(f"{a.entrada}/**/*.json", recursive=True):
        j = json.load(open(f))
        if "lote" not in Path(j["arquivo"]).parent.name and "colab_0" not in Path(j["arquivo"]).parent.name:
            continue
        j["ceu"] = Path(j["arquivo"]).stem
        linhas.append(j)
    df = pd.DataFrame(linhas).drop_duplicates(["ceu", "familia", "metodo", "geom"])
    out = []
    for (fam, met, geo), g in df.groupby(["familia", "metodo", "geom"]):
        mit, lim, ora = (np.array(g[c].tolist()) for c in ("cl_mit", "cl_limpo", "cl_oraculo"))
        lin = dict(familia=fam, metodo=met, geom=geo, ceus=len(g), erro_F=g.erro_F.mean(), chi2=g.chi2.mean(),
                   segundos=g.segundos.mean())
        for b, (i, k) in BANDAS.items():
            x, y, o = mit[:, i:k].mean(1), lim[:, i:k].mean(1), ora[:, i:k].mean(1)
            lin[f"R {b}"], lin[f"EP {b}"] = razao(x, y)
            lin[f"Rorac {b}"] = o.mean() / y.mean()
        out.append(lin)
    t = pd.DataFrame(out).sort_values(["familia", "metodo", "geom"])
    Path(a.saida).mkdir(parents=True, exist_ok=True)
    t.to_csv(f"{a.saida}/tabela.csv", index=False)
    cols = ["familia", "metodo", "geom", "ceus", "erro_F"] + [f"R {b}" for b in BANDAS]
    with open(f"{a.saida}/resumo.md", "w") as fh:
        fh.write(t[cols].to_markdown(index=False, floatfmt=".4f"))
    print(t[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = sorted(t.familia.unique())
    fig, ax = plt.subplots(1, len(fams), figsize=(5 * len(fams), 4), sharey=True, squeeze=False)
    xs = np.arange(len(BANDAS))
    for axi, fam in zip(ax[0], fams):
        for _, r in t[t.familia == fam].iterrows():
            y = [r[f"R {b}"] for b in BANDAS]
            e = [r[f"EP {b}"] for b in BANDAS]
            axi.errorbar(xs, y, e, marker="o", ms=3, capsize=2, ls="--" if r.geom == "aleatorias" else "-",
                         label=f"{r.metodo} · {r.geom}")
        axi.axhline(1, color="k", lw=.8)
        axi.set_xticks(xs, list(BANDAS))
        axi.set_title(fam)
        axi.set_xlabel("ℓ")
    ax[0][0].set_ylabel("⟨C corrigido⟩ / ⟨C limpo⟩")
    ax[0][-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{a.saida}/figura.png", dpi=130)


if __name__ == "__main__":
    main()
