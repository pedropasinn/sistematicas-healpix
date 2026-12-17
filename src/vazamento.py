"""Testes pareados de validação espacial no bin 1. Índices HEALPix RING."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import healpy as hp
import numpy as np

from src import espectro as E
from src import metodos

RAIZ = Path(__file__).resolve().parents[1]
MOCKS = RAIZ / "saidas/mocks/bin1"
OUT = RAIZ / "saidas/c2"
FAMILIAS = ("gauss", "limpo", "linear", "nao_linear", "nao_local", "degrau", "aditiva")
METODOS = ("linear", "quadratica", "boost", "rede")
GEOM = (0, 4, 8, 16)
BORDAS = np.array([2, 10, 20, 50, 80, 130, 180])


def carregar(pasta=MOCKS):
    from src.dados import carregar_tabela
    t = carregar_tabela(bin=1)
    with np.load(pasta / "geometria.npz") as g:
        for k in ("fpix", "hpix"):
            np.testing.assert_array_equal(t[k], g[k])
        t.update(regiao=g["regiao"], cl=g["cl_pix"])
    return t


def pais(hpix, nside, ns):
    if ns > nside or nside % ns:
        raise ValueError("Resolução do pai inválida")
    return hp.ring2nest(nside, hpix) // (nside // ns)**2


def dobras(t, ns, semente=42):
    """Replica exatamente o sorteio de rodar_referencias, incluindo a ordem."""
    rng = np.random.default_rng(semente)
    if not ns:
        return rng.integers(0, 5, len(t["hpix"]))
    u, i = np.unique(pais(t["hpix"], t["nside"], ns), return_inverse=True)
    return rng.integers(0, 5, len(u))[i]


def rebaixar(t, ns):
    """Soma contagens e áreas. 'f' na saída é em unidades do pixel novo."""
    h, inv = np.unique(hp.nest2ring(ns, pais(t["hpix"], t["nside"], ns)),
                       return_inverse=True)
    f = t["fpix"]
    a = np.bincount(inv, f)
    def soma(y):
        return np.bincount(inv, y)
    def media(y):
        return soma(f*y)/a
    return dict(hpix=h, fpix=a/(t["nside"]/ns)**2, nside=ns, nomes=t["nomes"],
                n=soma(t["n"]), s=np.column_stack([media(x) for x in t["s"].T]),
                soma=soma, media=media, inv=inv)


def gaussiano(t, i):
    """CAMB já com janela 256, corte em 191 para limitar a cauda negativa."""
    estado = np.random.get_state()
    try:
        np.random.seed(730000+i)
        d = hp.synfast(t["cl"][:192], t["nside"], pol=False)[t["hpix"]]
    finally:
        np.random.set_state(estado)
    f = t["fpix"]
    taxa = t["n"].sum()/f.sum()*f*np.maximum(1+d, 0.)
    n = np.random.default_rng(830000+i).poisson(taxa)
    return d, n


def ceus(t, i, familias=FAMILIAS, pasta=MOCKS):
    if "gauss" in familias:
        d, n = gaussiano(t, i)
        yield "gauss", d, n, np.ones_like(d)
    if set(familias) - {"gauss"}:
        with np.load(pasta / f"mock_{i:04d}.npz") as m:
            d = m["delta"].astype(float)
            for k in familias:
                if k != "gauss":
                    f = np.ones_like(d) if k == "limpo" else m["F_"+k].astype(float)
                    yield k, d, m["n_"+k], f


@contextmanager
def limites(rapido, ns, threads=1):
    """Isola limites de CPU e de treino sem editar o código compartilhado."""
    import lightgbm as lgb
    import torch
    train = lgb.train
    set_threads = torch.set_num_threads
    def treinar(par, *args, **kwargs):
        par = dict(par, num_threads=threads)
        if rapido:
            par.update(min_data_in_leaf=round(2000*(ns/256)**2))
            kwargs["num_boost_round"] = 200
        return train(par, *args, **kwargs)
    set_threads(threads)
    with patch.object(lgb, "train", treinar), patch.object(
            torch, "set_num_threads", lambda _: set_threads(threads)):
        yield


def prever(t, n, metodo, dobra, rapido):
    opcoes = {}
    if metodo == "rede" and rapido:
        opcoes.update(epocas=25, paciencia=6, lote=1024)
    return metodos.prever_fora_da_dobra(metodo, n, t["fpix"], t["s"], dobra, **opcoes)


def contraste(d, f):
    return (1+d)/(1+np.average(d, weights=f))-1


def medidas(t, n, verdade, F, pred):
    """Auto com subtração de Poisson, cruzado latente e erro de seleção a δ=0."""
    ns, h, f = t["nside"], t["hpix"], t["fpix"]
    w = 1/pred
    y = E.sobredensidade(n, f, w)
    lmax = min(3*ns-1, 300)
    auto = E.pseudo_cl(ns, h, y, f, lmax) - E.ruido_poisson(n, f, ns, w)
    cross = hp.anafast(E.mapa_cheio(ns, h, y*f), E.mapa_cheio(ns, h, verdade*f),
                       lmax=lmax)/(f@f/hp.nside2npix(ns))
    r = metodos.normalizar(F*w, f)-1
    return dict(auto=E.binar(auto, BORDAS)[1], cross=E.binar(cross, BORDAS)[1],
                rms=np.sqrt(np.average(r*r, weights=f)))


def analisar(t, baixo, i, familias, metodos_fit, geometrias, rapido, pasta):
    """Um céu é a unidade independente. Cada linha é uma banda."""
    f, h, ns = baixo["fpix"], baixo["hpix"], baixo["nside"]
    ds = {j: dobras(baixo, j) for j in geometrias}
    for fam, d, n, F in ceus(t, i, familias, pasta):
        v = contraste(baixo["media"](d), f)
        cl = E.pseudo_cl(ns, h, v, f, min(3*ns-1, 300))
        verdade = E.binar(cl, BORDAS)[1]
        cont, alvo = baixo["soma"](n), baixo["media"](F)
        def linhas(nome, geo, p):
            medidas_fit = medidas(baixo, cont, v, alvo, p)
            for k, c in enumerate(verdade):
                yield dict(i=i, familia=fam, metodo=nome, bloco=geo, ell=BORDAS[k],
                           verdade=c, auto=medidas_fit["auto"][k], cross=medidas_fit["cross"][k],
                           rms=medidas_fit["rms"], negativos=int((d < -1).sum()))
        yield from linhas("bruto", -1, np.ones_like(f))
        if fam not in ("gauss", "limpo"):
            yield from linhas("inverso_F", -1, alvo)
        for metodo in metodos_fit:
            for j, dobra in ds.items():
                yield from linhas(metodo, j, prever(baixo, cont, metodo, dobra, rapido))


def localizar(t, quantidade=40000):
    """Regressão 1-NN dos vetores unitários. Sem RA, Dec ou hpix nas entradas."""
    from scipy.spatial import cKDTree
    vetor = np.array(hp.pix2vec(t["nside"], t["hpix"])).T
    rng = np.random.default_rng(173)
    ix = rng.choice(len(vetor), quantidade, replace=False)
    s = t["s"]
    for ns in (-1, *GEOM):
        dobra = dobras(t, max(ns, 0))
        pred = np.empty_like(ix)
        for k in range(5):
            te = dobra[ix] == k
            tr = np.flatnonzero((dobra != k) & (dobra != (k+1) % 5))
            if ns == -1:
                pred[te] = rng.choice(tr, te.sum())
            else:
                z = metodos.padronizador(s[tr])
                arvore = cKDTree(z(s[tr]))
                pred[te] = tr[arvore.query(z(s[ix[te]]), workers=1)[1]]
        ang = np.rad2deg(np.arccos((vetor[ix]*vetor[pred]).sum(1).clip(-1, 1)))
        r = dict(bloco=ns, n=len(ix), mediana=np.median(ang), p90=np.quantile(ang, .9),
                 ate1=np.mean(ang <= 1), ate5=np.mean(ang <= 5))
        for j in (8, 16, 32):
            pai = pais(t["hpix"], t["nside"], j)
            r["acerto"+str(j)] = np.mean(pai[ix] == pai[pred])
        yield r


def auditar(t):
    from src.dados import carregar_tabela
    f, n, p = t["fpix"], t["n"], t["peso_linear_publico"]
    assert (n[~np.isfinite(p)] == 0).all()
    pub = np.nan_to_num(p, nan=1.)
    res = dict(divergencias=int(np.sum(carregar_tabela()["regiao"] != t["regiao"])),
               ausentes=int(np.isnan(p).sum()), quantis=np.nanpercentile(p, [1, 50, 99]).tolist())
    ws = dict(bruto=np.ones_like(p), coluna=pub, inverso=1/pub)
    for geom in ("referencias", "referencias_blocos_8"):
        arq = RAIZ / "saidas" / geom / "F_boost.npy"
        if arq.exists():
            ws[geom] = 1/np.load(arq)
    for k, w in ws.items():
        y = E.sobredensidade(n, f, w)
        auto = E.pseudo_cl(256, t["hpix"], y, f, 300) - E.ruido_poisson(n, f, 256, w)
        res[k] = dict(chi2=E.chi2_densidade(n, f, t["s"], w)[0],
                      total=(n*w).sum()/n.sum(), cl80=auto[80:130].mean())
    return res


def operador(t, dobra):
    """H = U Vᵀ na linearização em y=0. Inclui a média estimada no treino.

    A operação completa em contraste não centrado é P(I-H) onde
    P subtrai a média ponderada global. H1=0, portanto basta centrar antes
    e aplicar I-(PU)Vᵀ. O bloco de validação também é retirado do ajuste.
    """
    f = t["fpix"]
    x = metodos.padronizador(t["s"])(t["s"])
    u, v = [np.zeros((len(f), 5*x.shape[1])) for _ in range(2)]
    for k in range(5):
        te = dobra == k
        tr = ~te & (dobra != (k+1) % 5)
        z = x-np.average(x[tr], axis=0, weights=f[tr])
        w = f[tr, None]*z[tr]
        col = slice(k*x.shape[1], (k+1)*x.shape[1])
        u[te, col] = z[te]
        v[tr, col] = np.linalg.solve(z[tr].T@w, w.T).T
    return u-np.average(u, axis=0, weights=f), v


def diferenca_cov(S, u, v):
    """(I-H) S (I-H)ᵀ - S, para H=uvᵀ. Evita produtos cúbicos."""
    b = S @ v
    q = u @ (.5*(v.T@b)) - b
    return u@q.T + q@u.T


def teoria_linear(t, nmc=512):
    """Compara a previsão da covariância completa com sorteios harmônicos."""
    from scipy.special import j1
    ns = 32
    r = rebaixar(t, ns)
    f, h = r["fpix"], r["hpix"]
    a = f/f.sum()
    ell = np.arange(3*ns)
    x = np.sqrt(ell*(ell+1)*hp.nside2pixarea(ns)/np.pi)
    cl = t["cl"][:len(ell)].copy()
    cl[1:] *= (2*j1(x[1:])/x[1:])**2
    xyz = np.array(hp.pix2vec(ns, h))
    ang = xyz.T@xyz
    np.clip(ang, -1, 1, out=ang)
    np.arccos(ang, out=ang)
    ang *= 65536/np.pi
    # Interpolação em cos(theta), concentrando amostras perto dos polos.
    theta = np.linspace(0, np.pi, 65537)
    xi = np.polynomial.legendre.legval(np.cos(theta), cl*(2*ell+1)/(4*np.pi))
    S = np.empty_like(ang)
    def indices(lo):
        j = slice(lo, lo+128)
        idx = np.minimum(ang[j].astype(np.int32), 65535)
        return j, idx, ang[j]-idx
    for lo in range(0, len(f), 128):
        j, idx, frac = indices(lo)
        S[j] = xi[idx]*(1-frac)+xi[idx+1]*frac
    b = S@a
    S += a@b
    S -= b[:, None]
    S -= b
    op = {nsb: operador(r, dobras(r, nsb)) for nsb in (0, 8)}
    y = np.random.default_rng(99).normal(size=len(f))
    erros = {}
    for nsb, (u, v) in op.items():
        p = prever(r, f*(1+1e-6*y), "linear", dobras(r, nsb), False)
        erros[nsb] = float(np.max(abs((p-1)*1e6-u@(v.T@y))))
        assert erros[nsb] < 1e-5
    # Traço com núcleo de Legendre. Mesma quadratura direta que anafast(iter=0).
    bordas = [2, 10, 20, 50, 80]
    kernels = []
    for l, b in zip(bordas, bordas[1:]):
        coef = np.r_[np.zeros(l), np.ones(b-l)/(b-l)]
        kernels.append(np.polynomial.legendre.legval(np.cos(theta), coef))
    def tracos(m):
        m *= f[:, None]
        m *= f
        hist = np.zeros_like(theta)
        for lo in range(0, len(f), 128):
            j, idx, frac = indices(lo)
            hist[:-1] += np.bincount(idx.ravel(), (m[j]*(1-frac)).ravel(), minlength=65536)
            hist[1:] += np.bincount(idx.ravel(), (m[j]*frac).ravel(), minlength=65536)
        tot = np.array(kernels)@hist
        return tot*hp.nside2pixarea(ns)/(f@f)
    base = tracos(S.copy())
    teorico = {j: tracos(diferenca_cov(S, *par))/base for j, par in op.items()}
    del S, ang
    def medir(d):
        m = E.mapa_cheio(ns, h, f*d)
        return E.binar(hp.anafast(m, iter=0, lmax=79), bordas)[1]
    amostras = []
    estado = np.random.get_state()
    try:
        np.random.seed(8371)
        for _ in range(nmc):
            d = hp.synfast(cl, ns, pol=False)[h]
            d -= a@d
            amostras.append([medir(d)] + [medir(d-u@(v.T@d)) for u, v in op.values()])
    finally:
        np.random.set_state(estado)
    amostras = np.asarray(amostras)
    res = []
    for k, j in enumerate(op, 1):
        razao, se = razao_medias(amostras[:, k], amostras[:, 0])
        for l, pred, obs, erro in zip(bordas, teorico[j], razao, se):
            res.append(dict(bloco=j, ell=l, teoria=1+pred, medida=obs, ep=erro,
                            erro_derivada=erros[j], nmc=nmc, npix=len(f)))
    return res


def razao_medias(num, den):
    """Erro padrão pelo método delta com pareamento por céu, coluna a coluna."""
    num, den = np.asarray(num), np.asarray(den)
    r = num.mean(axis=0)/den.mean(axis=0)
    return r, (num-r*den).std(axis=0, ddof=1)/(np.sqrt(len(num))*den.mean(axis=0))
