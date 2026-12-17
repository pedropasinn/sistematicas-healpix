"""Inferência gaussiana conjunta em pixels, com marginalização analítica.

S é a covariância de sinal em A=1, N é diagonal e conhecida. A base
generalizada de S e N é compartilhada entre priors e entre todos os céus.
"""
import healpy as hp
import numpy as np
from scipy.linalg import eigh, solve_triangular
from scipy.spatial import cKDTree
from scipy.special import j1

from src import vazamento as V


def interpolar(tabela, indice):
    """Interpolação linear em grade uniforme, com proteção contra arredondamento."""
    x = np.clip(indice, 0., len(tabela)-1)
    j = np.minimum(x.astype(np.int32), len(tabela)-2)
    return tabela[j]+(x-j)*(tabela[j+1]-tabela[j])


def sinal(t, r, cl, raio=4.):
    """Janela de disco a grandes distâncias e soma explícita dos filhos perto.

    A curta distância (incluindo variâncias) calcula Σ a_i a_j ξ_ij / Σa_i Σa_j
    com as áreas reais e as posições nativas. Evita construir a matriz em 256.
    """
    n = len(r["hpix"])
    xyz = np.column_stack(hp.pix2vec(t["nside"], t["hpix"]))
    centro = np.column_stack([r["media"](x) for x in xyz.T])
    centro /= np.linalg.norm(centro, axis=1)[:, None]
    ell = np.arange(len(cl))
    coef = cl*(2*ell+1)/(4*np.pi)
    x = np.sqrt(ell*(ell+1)*hp.nside2pixarea(r["nside"])/np.pi)
    janela = np.ones_like(x)
    janela[1:] = 2*j1(x[1:])/x[1:]
    theta = np.linspace(0, np.pi, 65537)
    xi = np.polynomial.legendre.legval(np.cos(theta), coef*janela**2)
    S = np.empty((n, n), order="F")
    for k in range(0, n, 128):
        col = slice(k, k+128)
        ang = np.arccos((centro@centro[col].T).clip(-1., 1.))
        S[:, col] = interpolar(xi, ang*((len(xi)-1)/np.pi))

    # Tabela em 1-cosθ para todos os pares de filhos dos dois pixels.
    inv = r["inv"]
    p = hp.ring2nest(t["nside"], t["hpix"])
    m = (t["nside"]//r["nside"])**2
    a = np.zeros((n, m))
    a[inv, p % m] = t["fpix"]
    a /= a.sum(axis=1)[:, None]
    vet = np.zeros((n, m, 3))
    vet[inv, p % m] = xyz
    limite = 1-np.cos(np.deg2rad(raio)+4*hp.max_pixrad(r["nside"]))
    dt = np.linspace(0, limite, 65537)
    xi = np.polynomial.legendre.legval(1-dt, coef)
    pares = cKDTree(centro).query_pairs(2*np.sin(np.deg2rad(raio/2)), output_type="ndarray")
    pares = np.vstack((pares, np.repeat(np.arange(n)[:, None], 2, axis=1)))
    for k in range(0, len(pares), 128):
        i, j = pares[k:k+128].T
        u = 1-vet[i]@vet[j].transpose(0, 2, 1)
        bloco = interpolar(xi, u*((len(xi)-1)/limite))
        S[i, j] = S[j, i] = np.einsum("ij,ijk,ik->i", a[i], bloco, a[j])
    return S


def modelos(t, r):
    """Prior empírico diagonal congelado e projeções. Primeira coluna é a média."""
    f, s = r["fpix"], r["s"]
    media = np.average(s, axis=0, weights=f)
    sd = np.sqrt(np.average((s-media)**2, axis=0, weights=f))
    x = (s-media)/sd
    # Coeficientes regionais na mesma escala, separando os filhos de fronteira.
    ajustes = []
    for reg in sorted(set(t["regiao"])):
        mask = t["regiao"] == reg
        a = r["soma"](mask*t["fpix"])
        ok = a > 0
        z = np.column_stack([r["soma"](mask*t["fpix"]*v)[ok] for v in t["s"].T])
        z = (z/a[ok, None]-media)/sd
        y = r["soma"](mask*t["n"])[ok]/a[ok]
        y /= np.average(y, weights=a[ok])
        ajustes.append(np.linalg.lstsq(np.c_[np.ones(len(z)), z]*np.sqrt(a[ok, None]),
                                       y*np.sqrt(a[ok]), rcond=None)[0][1:])
    sigma = np.std(ajustes, axis=0, ddof=1)
    assert np.all(sigma > 0)
    tres = [r["nomes"].index(k) for k in ("EBV", "estrelas", "GALDEPTH_Z")]
    Z = np.column_stack([np.ones(len(x)), x])
    indices = np.arange(Z.shape[1])
    casos = {"sem": ([0], [0.]),
             "projecao": (indices, np.zeros(len(indices))),
             "prior16": (indices, np.r_[0., 1/sigma**2]),
             "prior3": (np.r_[0, np.array(tres)+1], np.r_[0., 1/sigma[tres]**2])}
    return Z, casos, sigma


def diagonalizar(S, ruido):
    """Transformação W com W N Wᵀ = I e W S Wᵀ = diag(d). Consome S."""
    q = 1/np.sqrt(ruido)
    S *= q[:, None]
    S *= q
    d, u = eigh(S, overwrite_a=True, driver="evd", check_finite=False)
    if d[0] < -1.e-8:
        raise ValueError(f"Covariância indefinida, autovalor {d[0]}")
    u *= q[:, None]
    return d, u.T


def curvas(d, z, y, casos, grade):
    """-2 log L marginal (constantes independentes de A omitidas).

    y e z já branqueados e rodados. Para prior plano, o logdet da pequena
    matriz de Gram deve permanecer na expressão (verossimilhança restrita).
    """
    inv = 1/(1+grade[:, None]*d)
    base = inv@(y*y) - np.log(inv).sum(axis=1)[:, None]
    curvas = {nome: base.copy() for nome in casos}
    for k, peso in enumerate(inv):
        zt = z.T*peso
        g = zt@z
        b = zt@y
        for nome, (j, precisao) in casos.items():
            L = np.linalg.cholesky(g[np.ix_(j, j)]+np.diag(precisao))
            q = solve_triangular(L, b[j], lower=True, check_finite=False)
            curvas[nome][k] += 2*np.log(L.diagonal()).sum()-(q*q).sum(axis=0)
    return curvas


def estimar(grade, curva):
    """Máxima verossimilhança e intervalo Δ(-2 log L)=1 por spline cúbica."""
    from scipy.interpolate import CubicSpline
    from scipy.optimize import brentq
    i = curva.argmin()
    if i == 0 or i == len(grade)-1:
        raise ValueError("Máximo fora da grade")
    f = CubicSpline(grade, curva-curva[i])
    a = brentq(f.derivative(), grade[i-1], grade[i+1])
    def borda(x):
        return f(x)-f(a)-1
    lo = brentq(borda, grade[0], a)
    hi = brentq(borda, a, grade[-1])
    return dict(A=a, inferior=lo, superior=hi, largura=(hi-lo)/2, cobre=int(lo <= 1 <= hi))


def observacoes(t, r, familias, ids, pasta, reais):
    """Mesma nbar fiducial, com monopolo marginalizado em todas as análises."""
    f = r["fpix"]
    nbar = r["n"].sum()/f.sum()
    dobras = {j: V.dobras(r, j) for j in (0, 8)}
    ys, chaves = [], []
    def incluir(n, nome, i):
        chaves.append((nome, i))
        y = [n/(nbar*f)-1]
        for j in (0, 8):
            p = V.prever(r, n, "linear", dobras[j], False)
            ponderado = n/p
            ponderado *= n.sum()/ponderado.sum()
            y.append(ponderado/(nbar*f)-1)
        ys.append(y)
    if reais:
        incluir(r["n"], "dados", -1)
    for i in ids:
        for nome, _, n, _ in V.ceus(t, i, familias, pasta):
            incluir(r["soma"](n), nome, i)
    return chaves, np.asarray(ys).transpose(2, 1, 0), 1/(nbar*f)


def ajustar(t, r, ids, pasta, gauss):
    Z, casos, sigma = modelos(t, r)
    familias = ["gauss"] if gauss else V.FAMILIAS[1:]
    chaves, y, ruido = observacoes(t, r, familias, ids, pasta, not gauss)
    cl = t["cl"][:192] if gauss else t["cl"]
    S = sinal(t, r, cl)
    print("S pronta", S.shape, "gauss", gauss, flush=True)
    d, w = diagonalizar(S, ruido)
    del S
    print("Autovalores", d.min(), d.max(), flush=True)
    yz = (w@y.reshape(len(d), -1)).reshape(y.shape)
    z = w@Z
    del w
    grade = np.arange(.15, 2.601, .015)
    todas = curvas(d, z, yz[:, 0], casos, grade)
    for k, nome in enumerate(("peso_pixel", "peso_b8"), 1):
        todas[nome] = curvas(d, z[:, :1], yz[:, k], {"sem": casos["sem"]}, grade)["sem"]
    linhas = [dict(familia=fam, i=i, metodo=metodo, **estimar(grade, c))
              for metodo, conj in todas.items() for (fam, i), c in zip(chaves, conj.T)]
    meta = dict(sigma=dict(zip(t["nomes"], sigma.tolist())), pixels=len(d),
                d_min=d.min(), d_max=d.max(), ruido_min=ruido.min(), ruido_max=ruido.max())
    return linhas, meta
