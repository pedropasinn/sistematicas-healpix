"""Resumos pareados e figura. Reamostrar índices inteiros conserva o pareamento."""
import argparse

from c5_ambiente import OUT
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.vazamento import razao_medias


def resumo(pasta):
    dados = pd.read_csv(pasta/"ceus.csv").sort_values("i")
    def vetor(t, k):
        np.testing.assert_array_equal(t.i, np.arange(50))
        return t[k].to_numpy()
    ref = vetor(dados.query("familia == 'limpo' and metodo == 'bruto'"), "A")
    sigma = ref.std(ddof=1)
    b = np.random.default_rng(240006).integers(0, 50, (10000, 50))
    sb = ref[b].std(1, ddof=1)
    saida = []
    for fam, grupo in dados[dados.familia != "gauss"].groupby("familia", sort=False):
        linear = vetor(grupo[grupo.metodo == "linear16"], "rms")
        estreito = vetor(grupo[grupo.metodo == "estreito"], "rms")
        for nome, g in grupo.groupby("metodo", sort=False):
            A, rms = vetor(g, "A"), vetor(g, "rms")
            d = dict(familia=fam, metodo=nome, n=len(A), sigma_ref=sigma,
                     base=g.rms_base.mean(), ativos=g.ativo.sum(min_count=1),
                     A_latente=g.A_delta.mean(), A=A.mean(), dispersao=A.std(ddof=1))
            for k, x in (("rms", rms), ("dif_linear", rms-linear),
                         ("dif_estreito", rms-estreito), ("vies", A-1), ("desloc", A-ref)):
                norm = k in ("vies", "desloc")
                d[k] = x.mean()/(sigma if norm else 1.)
                d["ep_"+k] = x.std(ddof=1)/np.sqrt(len(x))/(sigma if norm else 1.)
                amostras = x[b].mean(1)/(sb if norm else 1.)
                d[k+"_inf"], d[k+"_sup"] = np.quantile(amostras, [.025, .975])
            saida.append(d)
    tabela = pd.DataFrame(saida)
    tabela.to_csv(pasta/"resumo.csv", index=False)
    print("sigma_ref", sigma)
    print(tabela[["familia","metodo","ativos","base","rms","dif_linear","ep_dif_linear",
                  "A","vies","ep_vies","desloc","ep_desloc"]].round(6).to_string(index=False))
    print(pd.crosstab(dados.query("metodo=='largo'").familia,
                      dados.query("metodo=='largo'").grupo))
    return tabela


def potencia(pasta):
    dados = pd.read_csv(pasta/"bandas.csv").sort_values("i")
    linhas = []
    for (fam, ell), grupo in dados.groupby(["familia", "ell"]):
        bruto = grupo[grupo.metodo == "bruto"]
        bloco = grupo[grupo.metodo == "bloco8"]
        oraculo = grupo[grupo.metodo == "oraculo"]
        if oraculo.empty:
            oraculo = bruto
        for nome, g in grupo.groupby("metodo"):
            np.testing.assert_array_equal(g.i, np.arange(10 if fam == "gauss" else 50))
            d = dict(familia=fam, ell=ell, metodo=nome, n=len(g))
            for k in ("auto", "cross"):
                y, x = g[k].to_numpy(), bruto[k].to_numpy()
                for chave, num, den in (("rec", y, g.verdade.to_numpy()),
                                        ("perda", x-y, x),
                                        ("dif_bloco", y-bloco[k].to_numpy(), x),
                                        ("dif_oraculo", y-oraculo[k].to_numpy(), g.verdade.to_numpy())):
                    col = k+"_"+chave
                    d[col], d["ep_"+col] = razao_medias(num, den)
            linhas.append(d)
    r = pd.DataFrame(linhas)
    r.to_csv(pasta/"potencia.csv", index=False)
    print(r.query("familia in ['gauss','limpo'] and ell in [2,80]").round(6).to_string(index=False))
    return r


def figura(pasta, r, pot):
    nomes = ["linear", "nao_linear", "nao_local", "degrau", "aditiva", "fora"]
    rotulos = ["Linear", "Não linear", "Halo", "Degrau", "Aditiva", "Ortogonal"]
    cores = dict(linear16="#7a7c86", estreito="#d6742a", largo="#006d71")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 4.9), sharey=True)
    b.axvspan(-.2, .2, color="#e3f0ee")
    b.axvline(0, lw=.7, color="#006d71")
    c.axvline(0, lw=.7, color="#006d71")
    for j, (k, cor) in enumerate(cores.items()):
        s = r[r.metodo == k].set_index("familia").loc[nomes]
        p = pot[(pot.metodo == k)&(pot.ell == 2)].set_index("familia").loc[nomes]
        y = np.arange(6)+(j-1)*.22
        kw = dict(color=cor, fmt="o", markersize=5, capsize=2, lw=1.3)
        a.errorbar(s.rms*100, y, xerr=s.ep_rms*100, label=["Linear 16", "Estreito", "Largo"][j], **kw)
        b.errorbar(s.vies, y, xerr=s.ep_vies, **kw)
        c.errorbar(p.cross_dif_oraculo*100, y, xerr=p.ep_cross_dif_oraculo*100, **kw)
    for ax, titulo in zip((a,b,c), ("Erro relativo de F (%)", "Viés de A / σ de referência",
                                     "Cruzado − oráculo (% de δ)")):
        ax.set_title(titulo, loc="left", fontsize=11, pad=12, weight="bold")
        ax.set_yticks(range(6), rotulos)
        ax.grid(axis="x", alpha=.18)
        ax.axhline(4.5, color="#bbbbbb", lw=.8, ls="--")
        ax.spines[["top","left","right"]].set_visible(False)
        ax.tick_params(length=0, pad=7)
    a.invert_yaxis()
    fig.legend(loc="lower left", ncol=3, bbox_to_anchor=(.075,.009), frameon=False)
    fig.text(.54,.055,"50 céus   ·   barras de 1 EP   ·   cruzado em ℓ 2–9", fontsize=10)
    fig.subplots_adjust(left=.11, right=.98, top=.87, bottom=.2, wspace=.23)
    fig.savefig(pasta/"diagnostico.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ns", type=int, choices=[64, 256], default=64)
    p.add_argument("--nome", default="principal")
    args = p.parse_args()
    if not args.nome.isidentifier():
        p.error("Nome inválido")
    pasta = OUT/args.nome/f"ns{args.ns}"
    figura(pasta, resumo(pasta), potencia(pasta))
