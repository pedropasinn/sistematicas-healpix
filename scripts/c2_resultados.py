"""Auditoria, posição, previsão linear, resumos pareados e figuras da tarefa 2."""
import argparse
import json

from c2_vazamento import V

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student

FIG = V.OUT/"figuras"
FIG.mkdir(exist_ok=True)
CORES = ["#b83926", "#017967", "#2854a1", "#8d4ba0"]
ROTULOS = ["Pixel", "Bloco 4", "Bloco 8", "Bloco 16"]
METODOS = ["Linear", "Quadrática", "Boosting", "Rede"]


def posicao(t):
    (V.OUT/"auditoria.json").write_text(json.dumps(V.auditar(t), indent=2))
    (V.OUT/"posicao.json").write_text(json.dumps(list(V.localizar(t)), indent=2))


def teoria(t):
    linhas = pd.DataFrame(V.teoria_linear(t))
    linhas.to_csv(V.OUT/"teoria.csv", index=False)
    print(linhas)


def figura_nativa():
    """Compara em 256 a alteração relativa ao mapa de contagem sem correção."""
    t = V.carregar()
    f, n = t["fpix"], t["n"]
    E = V.E
    def auto(p):
        y = E.sobredensidade(n, f, 1/p)
        c = E.pseudo_cl(256, t["hpix"], y, f, 300) - E.ruido_poisson(n, f, 256, 1/p)
        return E.binar(c, V.BORDAS)[1]
    arq = V.OUT/"nativo"/"00000_gauss.csv"
    sim = pd.read_csv(arq)
    bruto = sim[sim.bloco == -1]
    dados = auto(np.ones_like(n))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
    x = np.arange(len(dados))
    linhas = []
    for j, pasta in [(0, "referencias"), (2, "referencias_blocos_8")]:
        real = auto(np.load(V.RAIZ/"saidas"/pasta/"F_boost.npy"))/dados
        g = sim[sim.bloco == V.GEOM[j]]
        razao = g.auto.to_numpy()/bruto.auto.to_numpy()
        cruzado = g.cross.to_numpy()/bruto.cross.to_numpy()
        for k in x:
            linhas.append(dict(bloco=V.GEOM[j], ell=V.BORDAS[k], dados=real[k],
                               gauss=razao[k], cross_gauss=cruzado[k]))
        for ax, y in zip(axs, [real, razao]):
            ax.plot(x, y, "o-", color=CORES[j], label=ROTULOS[j])
        axs[1].plot(x, cruzado, "s--", ms=4, color=CORES[j], alpha=.75,
                    label=ROTULOS[j]+" × δ")
    pd.DataFrame(linhas).to_csv(V.OUT/"nativo"/"comparacao.csv", index=False)
    for ax, titulo in zip(axs, ["Dados reais", "Nulo gaussiano 0   •   um único céu"]):
        ax.set_title(titulo, loc="left", weight="bold")
        ax.set(xticks=x, xticklabels=[f"{l}–{b-1}" for l, b in zip(V.BORDAS, V.BORDAS[1:])])
        ax.axhline(1, color=".4", lw=.8)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False, fontsize=9)
    fig.supylabel("Potência após correção / antes")
    fig.supxlabel("Multipolos")
    fig.suptitle("Boosting com a configuração original em NSIDE 256", weight="bold")
    fig.savefig(FIG/"nativo.png", dpi=165)
    plt.close(fig)


def figura_teoria():
    pos = pd.read_json(V.OUT/"posicao.json")
    d = pd.read_csv(V.OUT/"teoria.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    cores = ["#8a8d91"]+CORES
    ax.barh(["Acaso"]+ROTULOS, 100*pos.ate1, color=cores)
    ax.invert_yaxis()
    for k, v in enumerate(pos.ate1):
        ax.text(100*v+1, k, f"{100*v:.2f}%", va="center")
    ax.set(xlim=(0, 100), xlabel="Previsões a até 1° (%)")
    ax.set_title("Posição estimada pelos 16 mapas", loc="left", weight="bold")
    for j, i in enumerate((0, 2)):
        g = d[d.bloco == V.GEOM[i]]
        x = np.arange(len(g))+(2*j-1)*.09
        bx.errorbar(x, g.medida, yerr=1.96*g.ep, color=CORES[i], fmt="o",
                    label=ROTULOS[i]+" · simulação", ms=5, capsize=3)
        bx.plot(x, g.teoria, "_", ms=18, mew=2, color="#242424",
                label=None if j else "Previsão linear")
    bx.axhline(1, lw=1, color=".6")
    bx.set(ylabel="Potência corrigida / inicial", xlabel="Multipolos",
           xticks=np.arange(4), xticklabels=["2–9", "10–19", "20–49", "50–79"])
    bx.set_title("Resposta do ajuste linear em NSIDE 32", loc="left", weight="bold")
    bx.legend(frameon=False, fontsize=9)
    fig.savefig(FIG/"posicao_teoria.png", dpi=165)
    plt.close(fig)


def resumir(pasta):
    config = json.loads((pasta/"parametros.json").read_text())
    d = pd.concat([pd.read_csv(p) for p in sorted(pasta.glob("[0-9]*_*.csv"))])
    esperado = {(f, i) for f in config["familias"] for i in d.i.unique()}
    if set(zip(d.familia, d.i)) != esperado:
        raise ValueError("Lote incompleto. Retome o treino antes de combinar os céus.")
    d = d.set_index(["familia", "metodo", "bloco", "ell", "i"]).sort_index()
    assert d.index.is_unique and np.isfinite(d.values).all()
    estat = []
    for chave, g in d.groupby(level=[0, 1, 2, 3]):
        fam, metodo, bloco, l = chave
        g = g.droplevel([0, 1, 2, 3])
        n = len(g)
        if n < 2:
            raise ValueError("Use ao menos duas sementes para a estatística")
        def grupo(fam, metodo, bloco):
            return d.loc[(fam, metodo, bloco, l)].loc[g.index]
        base = grupo(fam, "bruto", -1)
        ref = "gauss" if fam == "gauss" else "limpo"
        r = dict(familia=fam, metodo=metodo, bloco=bloco, ell=l, n=n,
                 rms=g.rms.mean(), ep_rms=g.rms.sem())
        for k in ("auto", "cross"):
            r[k], r["ep_"+k] = V.razao_medias(g[k], g.verdade)
            r[k+"_bruto"], r["ep_"+k+"_bruto"] = V.razao_medias(g[k]-base[k], g.verdade)
        if (ref, "bruto", -1, l) in d.index.droplevel(4):
            sem = grupo(ref, "bruto", -1)
            r["total"], r["ep_total"] = V.razao_medias(g.auto-sem.auto, g.verdade)
            if metodo != "inverso_F":
                limpo = grupo(ref, metodo, bloco)
                r["injecao"], r["ep_injecao"] = V.razao_medias(g.auto-limpo.auto, g.verdade)
        if bloco > 0 and (fam, metodo, 0, l) in d.index.droplevel(4):
            pix = grupo(fam, metodo, 0)
            for k in ("auto", "cross"):
                val, ep = V.razao_medias(g[k]-pix[k], g.verdade)
                r["dif_"+k], r["ep_dif_"+k] = val, ep
            r["dif_rms"] = (g.rms-pix.rms).mean()
            r["ep_dif_rms"] = (g.rms-pix.rms).sem()
            r["n_1pp"] = int(np.ceil((1.96*r["ep_dif_auto"]*np.sqrt(n)/.01)**2))
        estat.append(r)
    res = pd.DataFrame(estat)
    res.to_csv(pasta/"resumo.csv", index=False)
    if (set(config["familias"]) == set(V.FAMILIAS) and
            set(config["metodos"]) == set(V.METODOS) and
            set(config["geometrias"]) == set(V.GEOM)):
        figura_nulos(res, pasta)
        figura_residuo(res, pasta)


def figura_nulos(res, pasta):
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharex=True, sharey=True)
    for ax, m, nome in zip(axs.flat, V.METODOS, METODOS):
        for j, ns in enumerate(V.GEOM):
            g = res[(res.familia == "gauss") & (res.metodo == m) & (res.bloco == ns)]
            xt = np.arange(len(g))
            ax.errorbar(xt+(j-1.5)*.14, g.auto, yerr=student.ppf(.975, g.n-1)*g.ep_auto,
                        color=CORES[j], fmt="o", ms=4, label=ROTULOS[j], capsize=2)
        ax.axhline(1, color=".4", lw=.8)
        ax.set_title(nome, loc="left", weight="bold")
        ax.grid(axis="y", alpha=.2)
        ax.set(xticks=xt, xticklabels=[f"{l}–{b-1}" for l, b in zip(V.BORDAS, V.BORDAS[1:])])
    axs[0,0].legend(frameon=False, ncol=2, loc="lower right", fontsize=9)
    fig.supylabel("Razão das médias de potência   /   corrigida sobre latente")
    fig.supxlabel("Multipolos")
    fig.suptitle("Céus gaussianos sem contaminação   •   intervalos marginais de 95%", weight="bold")
    fig.savefig(FIG/(pasta.name+"_nulos.png"), dpi=165)
    plt.close(fig)


def figura_residuo(res, pasta):
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharex=True, sharey=True)
    fam = list(V.FAMILIAS[2:])
    for ax, m, nome in zip(axs.flat, V.METODOS, METODOS):
        for j, ns in enumerate([-1]+list(V.GEOM)):
            g = res[(res.metodo == ("bruto" if j == 0 else m)) &
                    (res.ell == 2) & (res.bloco == ns)].set_index("familia").loc[fam]
            ax.errorbar(np.arange(len(fam))+(j-2)*.14, g.rms*100,
                        yerr=100*student.ppf(.975, g.n-1)*g.ep_rms, capsize=2,
                        color=([".5"]+CORES)[j], fmt="o", ms=4,
                        label=(["Bruto"]+ROTULOS)[j])
        ax.set_title(nome, loc="left", weight="bold")
        ax.grid(axis="y", alpha=.2)
        ax.set(xticks=np.arange(5), xticklabels=["Linear", "Não linear", "Halo", "Degrau", "Aditiva"])
    axs[0,0].legend(frameon=False, ncol=3, fontsize=8, loc="upper right")
    fig.supylabel("RMS de seleção residual (%)")
    fig.suptitle("Contaminações conhecidas   •   média e intervalo marginal de 95%", weight="bold")
    fig.savefig(FIG/(pasta.name+"_residuos.png"), dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nome", default="piloto")
    ap.add_argument("--etapas", nargs="+", default=["posicao", "teoria", "figura", "resumo"])
    args = ap.parse_args()
    if "posicao" in args.etapas:
        posicao(V.carregar())
    if "teoria" in args.etapas:
        teoria(V.carregar())
    if "nativo" in args.etapas:
        figura_nativa()
    if "figura" in args.etapas:
        figura_teoria()
    if "resumo" in args.etapas:
        resumir(V.OUT/args.nome)
