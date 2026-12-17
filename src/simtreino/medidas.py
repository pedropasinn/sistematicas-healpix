"""Medições externas. A verdade só participa aqui, após congelar os modelos."""
import healpy as hp
import numpy as np

from src import espectro as E, metodos, vazamento as V
from .entrada import NBAR
from .modelo import prever


def variancias(t, r):
    """Variância exata do pai por soma de pares, com interpolação em ângulo."""
    cg = t["cg"]
    theta = np.linspace(0., np.pi, 131073)
    coef = cg*(2*np.arange(len(cg))+1)/(4*np.pi)
    xi = np.expm1(np.polynomial.legendre.legval(np.cos(theta), coef))
    n = len(r["e"])
    m = (256//r["nside"])**2
    inv, h = r["inv"], t["hpix"]
    ij = inv, hp.ring2nest(256, h) % m
    vet = np.zeros((n, m, 3))
    vet[ij] = np.column_stack(hp.pix2vec(256, h))
    a = np.zeros((n, m))
    a[ij] = t["fpix"]/r["soma"](t["fpix"])[inv]
    var = np.empty(n)
    for k in range(0, n, 1024):
        idx = slice(k, k+1024)
        v = vet[idx]
        ang = np.arccos((v@v.transpose(0, 2, 1)).clip(-1, 1))
        cov = np.interp(ang, theta, xi)
        var[idx] = np.einsum("ij,ijk,ik->i", a[idx], cov, a[idx])
    return var


def amplitude(n, e, pred, tr):
    return (np.sum((n/pred-e)**2)-np.sum(n/pred**2))/tr


def adversario(r, q, w):
    ra = hp.pix2ang(r["nside"], r["hpix"])[1]
    x = np.sin(23*ra)
    x -= w@x
    x -= q@(q.T@(w*x))
    x *= .05/np.sqrt(w@x**2)
    assert x.min() > -1 and np.max(np.abs(q.T@(w*x))) < 1.e-10
    return 1+x


def ceus(t, r, i, fora):
    if i < 10:
        # Reproduz V.gaussiano com a densidade de desenho, sem contagens reais.
        d, n = V.gaussiano(dict(t, n=np.array([NBAR*t["fpix"].sum()])), i)
        yield "gauss", r["media"](d), r["soma"](n), np.ones_like(fora)
    for fam, d, n, f in V.ceus(t, i, V.FAMILIAS[1:]):
        delta, cont = r["media"](d), r["soma"](n)
        assert cont.sum() == n.sum()
        yield fam, delta, cont, r["media"](f)
        if fam == "limpo":
            rng = np.random.default_rng(170000+i)
            novo = rng.binomial(cont.astype(int), np.minimum(fora, 1.))
            novo += rng.poisson(r["e"]*(1+delta)*np.maximum(fora-1, 0.))
            yield "fora", delta, novo, fora


def espectros(r, v):
    ns, h, f = r["nside"], r["hpix"], r["fpix"]
    norm = f@f/hp.nside2npix(ns)
    def alm(y):
        return hp.map2alm(E.mapa_cheio(ns, h, y*f), lmax=min(3*ns-1, 300), pol=False)
    def bandas(a, b):
        return E.binar(hp.alm2cl(a, b)/norm, V.BORDAS)[1]
    latente = alm(v)
    def medir(n, pred):
        peso = 1/pred
        a = alm(E.sobredensidade(n, f, peso))
        return bandas(a, a)-E.ruido_poisson(n, f, ns, peso), bandas(a, latente)
    return bandas(latente, latente), medir


def estimadores(r, n, dobra, q, w, modelos):
    f, s = r["fpix"], r["s"]
    yield "bruto", np.ones_like(f), {}
    lin = metodos.ajustar_linear(n, f, s)(s)
    yield "linear16", metodos.normalizar(lin, f), {}
    yield "bloco8", V.prever(r, n, "linear", dobra, False), {}
    for nome, mod in modelos.items():
        pred, score, ativo, prob = prever(n, w, q, mod)
        yield nome, pred[0], dict(escore=score[0], ativo=int(ativo[0]),
                                  grupo=mod["grupos"][prob[0].argmax()], prob=prob[0].max())


def avaliar(t, r, pasta, quantidade):
    import pandas as pd
    with np.load(pasta/"contexto.npz") as z:
        np.testing.assert_array_equal(z["hpix"], r["hpix"])
        q, w = z["q"], z["w"]
    np.testing.assert_allclose(w, r["fpix"]/r["fpix"].sum())
    np.testing.assert_allclose(q.T@(w[:, None]*q), np.eye(q.shape[1]), atol=1.e-9)
    np.testing.assert_allclose(w@q, 0, atol=1.e-9)
    modelos = {}
    for nome in ("estreito", "largo"):
        with np.load(pasta/(nome+".npz")) as z:
            modelos[nome] = dict(z)
    dobra = V.dobras(r, 8)
    fora = adversario(r, q, w)
    e = r["e"]
    tr = (e**2)@variancias(t, r)
    print("Traço", tr, "mínimo e máximo adversário", fora.min(), fora.max(), flush=True)
    resultados, bandas = [], []
    for i in range(quantidade):
        for fam, d, n, F in ceus(t, r, i, fora):
            v = V.contraste(d, r["fpix"])
            verdade, medir = espectros(r, v)
            opcoes = list(estimadores(r, n, dobra, q, w, modelos))
            if fam not in ("limpo", "gauss"):
                opcoes.append(("oraculo", F, {}))
            residual = F-1-q@(q.T@(w*(F-1)))
            for nome, p, extras in opcoes:
                assert np.all(p > 0) and abs(w@p-1) < 1.e-6
                chave = dict(i=i, familia=fam, metodo=nome)
                auto, cross = medir(n, p)
                if fam == "gauss" and i == 0 and nome == "bloco8":
                    ref = V.medidas(r, n, v, F, p)
                    for k, x in (("auto", auto), ("cross", cross)):
                        np.testing.assert_allclose(x, ref[k], rtol=1.e-11)
                A = amplitude(n, e, p, tr) if fam != "gauss" else np.nan
                resultados.append(dict(**chave, **extras, A=A, rms=np.sqrt(w@(p/F-1)**2),
                                        rms_base=np.sqrt(w@residual**2),
                                        A_delta=(e*d)@(e*d)/tr if fam != "gauss" else np.nan,
                                        minimo=p.min(), maximo=p.max()))
                for ell, cl, a, c in zip(V.BORDAS[:-1], verdade, auto, cross):
                    bandas.append(dict(**chave, ell=ell, verdade=cl, auto=a, cross=c))
        print("Céus avaliados", i+1, flush=True)
    pd.DataFrame(resultados).to_csv(pasta/"ceus.csv", index=False)
    pd.DataFrame(bandas).to_csv(pasta/"bandas.csv", index=False)
