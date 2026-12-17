"""Após o teste congelado, isolar a dependência do contexto e testar novas funções."""
from c5_ambiente import OUT
import numpy as np
import pandas as pd

from src import vazamento as V
from src.simtreino.entrada import entrada
from src.simtreino.medidas import amplitude, variancias
from src.simtreino.modelo import prever, padronizar

PASTA = OUT/"principal/ns64"


def troca(r, w, q, modelo, dados, ref, tr):
    """Todas as 50x50 combinações do céu que recebe e do que produz os pesos."""
    e = r["e"]
    sigma = ref.std(ddof=1)
    saida = []
    for fam in V.FAMILIAS[2:]:
        contagens = []
        for i in range(len(ref)):
            with np.load(V.MOCKS/f"mock_{i:04d}.npz") as z:
                contagens.append(r["soma"](z["n_"+fam]))
        n = np.array(contagens)
        p = prever(n, w, q, modelo)[0]
        mat = ((n*(n-1))@(1/p**2).T - 2*(n*e)@(1/p).T + e@e)/tr
        g = dados[dados.familia == fam]
        np.testing.assert_allclose(mat.diagonal(), g[g.metodo == "largo"].A, atol=1.e-10)
        oraculo = g[g.metodo == "oraculo"].A.to_numpy()
        def decompor(idx):
            bloco = mat[np.ix_(idx, idx)]
            proprio = np.trace(bloco)/len(idx)
            outro = (bloco.sum()-np.trace(bloco))/(len(idx)*(len(idx)-1))
            ideal = oraculo[idx].mean()
            return np.array([ideal-ref[idx].mean(), outro-ideal, proprio-outro,
                             proprio-ref[idx].mean()])/sigma
        ids = np.arange(len(ref))
        valores = decompor(ids)
        jk = np.stack([decompor(ids[ids != i]) for i in ids])
        ep = jk.std(axis=0)*np.sqrt(len(ids)-1)
        linha = dict(familia=fam)
        for k, x, s in zip(("oraculo", "outro_menos_oraculo", "proprio_menos_outro", "total"),
                           valores, ep):
            linha[k], linha["ep_"+k] = x, s
        saida.append(linha)
    return pd.DataFrame(saida)


def interacoes(r, w, q, modelos, ref, tr):
    """Ondulações e interações de poeira × seeing, sem remover a projeção."""
    def mapa(k):
        return padronizar(r["s"][:, r["nomes"].index(k)], w)
    poeira = mapa("EBV")
    linhas = []
    for i in range(len(ref)):
        rng = np.random.default_rng(200000+i)
        with np.load(V.MOCKS/f"mock_{i:04d}.npz") as z:
            d = r["media"](z["delta"].astype(float))
            limpo = r["soma"](z["n_limpo"]).astype(int)
        psf = mapa("PSFSIZE_"+rng.choice(list("GRZ")))
        u = np.tanh(rng.uniform(1, 3)*(poeira-rng.uniform(-.6, .6)))
        v = np.tanh(rng.uniform(1, 3)*(psf-rng.uniform(-.6, .6)))
        x = padronizar((u-w@u)*(v-w@v), w)
        fracao = np.sum((q.T@(w*x))**2)
        for amp in (.01, .03, .05):
            F = 1+amp*x
            assert F.min() > 0
            n = rng.binomial(limpo, np.minimum(F, 1.))
            n += rng.poisson(r["e"]*(1+d)*np.maximum(F-1, 0.))
            for nome in ("bruto", "estreito", "largo", "oraculo"):
                if nome in modelos:
                    pred, _, ativo, _ = prever(n, w, q, modelos[nome])
                    p, usou = pred[0], int(ativo[0])
                else:
                    p, usou = (F if nome == "oraculo" else np.ones_like(F)), np.nan
                A = amplitude(n, r["e"], p, tr)
                linhas.append(dict(i=i, amp=amp, metodo=nome, fracao=fracao, ativo=usou,
                                   rms=np.sqrt(w@(p/F-1)**2), A=A,
                                   desloc=(A-ref[i])/ref.std(ddof=1)))
    return pd.DataFrame(linhas)


if __name__ == "__main__":
    dados = pd.read_csv(PASTA/"ceus.csv").sort_values("i")
    ref = dados.query("familia=='limpo' and metodo=='bruto'").A.to_numpy()
    t, r = entrada(OUT, 64)
    tr = r["e"]**2@variancias(t, r)
    with np.load(PASTA/"contexto.npz") as z:
        q, w = z["q"], z["w"]
    modelos = {}
    for nome in ("estreito", "largo"):
        with np.load(PASTA/(nome+".npz")) as z:
            modelos[nome] = dict(z)
    a = troca(r, w, q, modelos["largo"], dados, ref, tr)
    a.to_csv(PASTA/"troca.csv", index=False)
    print(a.to_string(index=False), flush=True)
    b = interacoes(r, w, q, modelos, ref, tr)
    b.to_csv(PASTA/"interacoes.csv", index=False)
    print(b.groupby(["amp","metodo"]).agg({"fracao":"mean","ativo":"mean","rms":["mean","sem"],
                                           "desloc":["mean","sem"]}).to_string())
