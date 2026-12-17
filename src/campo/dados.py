"""Contagens reagrupadas e prior local derivado do espectro isotrópico."""
from pathlib import Path

import healpy as hp
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from src.dados import carregar_tabela

RAIZ = Path(__file__).resolve().parents[2]
OUT = RAIZ / 'saidas/c4'
MOCKS = RAIZ / 'saidas/mocks/bin1'
FAMILIAS = ('limpo', 'nao_linear', 'aditiva')


def media(x, w):
    return np.average(x, weights=w, axis=0)


def base(t, soma, area):
    """Spline cúbica de profundidade, termos lineares e interação, antes da soma."""
    f = t['fpix']
    def mapa(k):
        return t['s'][:, t['nomes'].index(k)]

    def pad(k):
        x = mapa(k)
        return np.clip((x-media(x, f))/np.sqrt(media((x-media(x, f))**2, f)), -4., 4.)

    from scipy.interpolate import BSpline
    z, s, e = map(pad, ('GALDEPTH_Z', 'PSFSIZE_Z', 'EBV'))
    nos = np.r_[[-4.]*4, -2., -1., -.5, 0., .5, 1., 2., [4.]*4]
    spline = BSpline.design_matrix(z, nos, 3).toarray()
    # A partição da unidade já inclui o intercepto. O prior regulariza a redundância.
    x = np.column_stack((spline, s, e, s*z))
    xp = np.column_stack([soma(f*v)/area for v in x.T])
    g = soma(f*mapa('estrelas'))/area
    return xp, g/media(g, area)


def geometria(ns):
    if ns not in (64, 128):
        raise ValueError('NSIDE deve ser 64 ou 128')
    t = carregar_tabela(bin=1)
    with np.load(MOCKS/'geometria.npz') as arq:
        for chave in ('fpix', 'hpix'):
            np.testing.assert_array_equal(t[chave], arq[chave])
        cg = arq['cl_gauss']
    nfilhos = (256//ns)**2
    nest = hp.ring2nest(256, t['hpix'])
    pais, inv = np.unique(nest//nfilhos, return_inverse=True)
    h = hp.nest2ring(ns, pais)
    def soma(y):
        return np.bincount(inv, weights=y)
    area = soma(t['fpix'])
    x, g = base(t, soma, area)
    obs = np.empty((len(h), 50, len(FAMILIAS)), np.int32)
    for i in range(50):
        with np.load(MOCKS/f'mock_{i:04d}.npz') as arq:
            for j, nome in enumerate(FAMILIAS):
                n = arq['n_'+nome]
                obs[:, i, j] = soma(n)
                assert obs[:, i, j].sum() == n.sum()
    # Filhos não observados têm peso zero.
    vet = np.empty((len(h), nfilhos, 3))
    ind = (pais[:, None]*nfilhos + np.arange(nfilhos)).ravel()
    vet[:] = np.column_stack(hp.pix2vec(256, ind, nest=True)).reshape(vet.shape)
    w = np.zeros(vet.shape[:2])
    w[inv, nest % nfilhos] = t['fpix']/area[inv]
    escala = t['n'].sum()/t['fpix'].sum()
    return dict(h=h, e=area*escala, x=x, g=g, n=obs, inv=inv, w=w, vet=vet, cg=cg)


def covariancias(vet, w, cg, pares):
    """Covariância dos logs de médias por área, por igualdade de dois momentos.

    No filho, ξδ = exp(ξg)−1. Soma sobre todos os pares de filhos de cada
    par solicitado, inclusive diagonal. O log é aplicado depois da soma.
    """
    ell = np.arange(len(cg))
    th = np.linspace(0., np.pi, 131073)
    xi = np.expm1(np.polynomial.legendre.legval(np.cos(th), cg*(2*ell+1)/(4*np.pi)))
    out = np.empty(len(pares))
    for k in range(0, len(out), 2048):
        i, j = pares[k:k+2048].T
        r = np.arccos(np.clip(vet[i]@vet[j].transpose(0, 2, 1), -1, 1))
        b = np.interp(r, th, xi)
        out[k:k+len(i)] = np.log1p(np.einsum('ij,ijk,ik->i', w[i], b, w[j]))
    return out


def vizinhos(d, m):
    """Fator de Vecchia D. Cada condicional usa até m antecessores próximos."""
    vet, w = d['vet'], d['w']
    centro = np.einsum('ij,ijk->ik', w, vet)
    centro /= np.linalg.norm(centro, axis=1)[:, None]
    n = len(w)
    prox = cKDTree(centro).query(centro, k=4*m+1)[1][:, 1:]
    i = np.arange(n)
    ant = np.where(prox < i[:, None], prox, n)
    ordem = np.argsort(ant == n, axis=1, kind='stable')
    ant = np.take_along_axis(ant, ordem[:, :m], axis=1)
    # Máscara das linhas com menos de m vizinhos, sobretudo nas bordas.
    linhas = np.column_stack((i, ant))
    a, b = np.tril_indices(m+1)
    j, k = linhas[:, a], linhas[:, b]
    codigo = np.maximum(j, k)*n + np.minimum(j, k)
    unicos, inv = np.unique(codigo.ravel(), return_inverse=True)
    reais = unicos < n*n
    pares = np.column_stack(divmod(unicos[reais], n))
    print('Pares de covariância', len(pares), flush=True)
    val = np.zeros(len(unicos))
    val[reais] = covariancias(vet, w, d['cg'], pares)
    cov = np.empty((n, m+1, m+1))
    cov[:, a, b] = cov[:, b, a] = val[inv].reshape(j.shape)
    diag = np.arange(1, m+1)
    cov[:, diag, diag] += ant == n
    beta = np.linalg.solve(cov[:, 1:, 1:], cov[:, 1:, :1])[:, :, 0]
    var = cov[:, 0, 0] - np.sum(beta*cov[:, 0, 1:], axis=1)
    if var.min() <= 0:
        raise ValueError('Variância condicional não positiva')
    dados = np.column_stack([np.ones(n), -beta])/np.sqrt(var[:, None])
    D = sparse.csr_matrix((dados.ravel(), np.minimum(linhas, n-1).ravel(),
                           np.arange(n+1)*(m+1)), shape=(n, n))
    D.eliminate_zeros()
    return D, cov[:, 0, 0]


def montar(ns, m=10):
    pasta = OUT/f'ns{ns}'
    pasta.mkdir(exist_ok=True, parents=True)
    d = geometria(ns)
    D, v = vizinhos(d, m)
    sparse.save_npz(pasta/'D.npz', D)
    np.savez(pasta/'dados.npz', v=v, **{k:d[k] for k in ('e','g','n','x','h','inv')})
    print(ns, len(v), v.min(), np.mean(v), v.max(), D.nnz, flush=True)
