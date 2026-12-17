"""H+I. Treino da resposta em pares independentes. As razões são de médias."""
import numpy as np

from src import espectro as E, vazamento as V
from . import contexto as C, medidas as B, modelo as M


def estimar(n, q, w, m, aj=None):
    p, _, ativo, prob = M.prever(n, w, q, m)
    if aj is not None:
        p, ativo = C.aplicar(n, q, w, aj)
    amp = np.sqrt((p-1)**2@w)
    x = np.column_stack([prob, (amp-.04)/.04])*ativo[:, None]
    return p, x


def pares(t, r, w, out):
    _, base, g = M.dicionario(t, r)
    for k, d in C.campos(t, r, out, 30000, 1536):
        rng = np.random.default_rng(130000+k)
        grupos = (k-30000+np.arange(len(d))) % 7
        f, extra = C.sortear(base, w, g, rng, grupos)
        f += extra  # só seleção multiplicativa, inclusive para o molde estelar
        taxa = r["e"]*(1+d.astype(float))
        n0 = rng.poisson(taxa)
        n = rng.binomial(n0, np.minimum(1., f))+rng.poisson(taxa*np.maximum(0., f-1))
        yield k, d, n0, n


def espectros(r, d, n, p, tr):
    """Colunas: A, seis autos e seis cruzados."""
    res = []
    for v, cont, peso in zip(d, n, p):
        _, medir = B.espectros(r, V.contraste(v.astype(float), r["fpix"]))
        auto, cross = medir(cont, peso)
        res.append(np.r_[B.amplitude(cont, r["e"], peso, tr), auto, cross])
    return np.array(res)


def aprender(x, y, limpo):
    # E[X (Y−Y0)] = E[X Xᵀ Y0] b para a transferência multiplicativa.
    # A é aditivo. Ridge equivalente a dez observações na escala de cada coluna.
    coef = []
    for j in range(y.shape[1]):
        den = limpo[:,j] if j else np.ones(len(x))
        gram = x.T@(den[:,None]*x)+10*den.mean()*np.eye(x.shape[1])
        np.linalg.cholesky(gram)
        coef.append(np.linalg.solve(gram, x.T@(y[:,j]-limpo[:,j])))
    return np.array(coef).T


def corrigir(y, x, coef):
    z = x@coef
    resp = 1+z[:,1:]
    if np.any(resp <= 0):
        raise ArithmeticError("Resposta não positiva")
    return np.column_stack([y[:,0]-z[:,0], y[:,1:]/resp])


def interacoes(r, dados, w):
    """Mesmas seleções, amplitudes e sementes de c5_diagnosticos."""
    def mapa(k):
        return M.padronizar(r["s"][:, r["nomes"].index(k)], w)
    poeira = mapa("EBV")
    lotes = {amp: dict(n=[], f=[]) for amp in (1,3,5)}
    for i, (d, n0) in enumerate(zip(dados["d"], dados["n"])):
        rng = np.random.default_rng(200000+i)
        psf = mapa("PSFSIZE_"+rng.choice(list("GRZ")))
        u = np.tanh(rng.uniform(1,3)*(poeira-rng.uniform(-.6,.6)))
        v = np.tanh(rng.uniform(1,3)*(psf-rng.uniform(-.6,.6)))
        x = M.padronizar((u-w@u)*(v-w@v), w)
        for amp, a in lotes.items():
            f = 1+amp/100*x
            n = rng.binomial(n0.astype(int), np.minimum(f, 1.))
            n += rng.poisson(r["e"]*(1+d)*np.maximum(f-1., 0.))
            a["n"].append(n)
            a["f"].append(f)
    return {"int"+str(k): dict(n=np.array(a["n"]), f=np.array(a["f"])) for k,a in lotes.items()}


def controle_p10(t, r, dados, w):
    u = C.p10(t,r,w)
    x = M.padronizar(.8*u[:,0]-.6*u[:,1], w)
    f = 1+.035*x
    assert f.min() > 0
    rng = np.random.default_rng(71250)
    n = rng.binomial(dados["n"].astype(int), np.minimum(f, 1.))
    n += rng.poisson(r["e"]*(1+dados["d"])*np.maximum(f-1., 0.))
    return dict(n=n, f=f)
