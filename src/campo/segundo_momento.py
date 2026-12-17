"""Teste de identificação por momentos fatoriais, sem o prior de amplitude."""
import numpy as np
from scipy.optimize import brentq

from .dados import MOCKS


def gemeo(m, inv, fp, i):
    """Só para a falsificação. Mesma tendência média que a aditiva, mas p=0.

    Na contagem de galáxias pura, aplica seleção multiplicativa 0,97+0,03 G.
    Em NSIDE 64 e 128 G é constante nos filhos de cada pai. Acoplamos a
    realização Poisson com a limpa por desbaste e superposição.
    """
    with np.load(MOCKS/f'mock_{i:04d}.npz') as arq:
        delta = np.bincount(inv, weights=fp*arq['delta'])/np.bincount(inv, weights=fp)
    rng = np.random.default_rng([i, 4141])
    fator = .97+.03*m.g
    n = m.n[:,i,0]
    return rng.binomial(n, np.minimum(1., fator))+rng.poisson(m.e*(1+delta)*np.maximum(fator-1., 0.))


def momentos(n, m):
    """Ajusta a tendência total por mínimos quadrados e usa só variância para p.

    E[(N/e−μ)²−N/e²] = V A (μ−pG)². O p desta equação pode sair
    negativo. A análise de sensibilidade não aplica prior nem censura.
    """
    g, e = m.g, m.e
    v = np.expm1(m.v)
    w = (v+1/e)**-1
    x = m.X[:, 1:]  # a soma das splines já inclui o intercepto
    y = n/e
    b = np.linalg.solve(x.T@(w[:, None]*x), x.T@(w*y))
    mu = x@b
    if mu.min() <= 0:
        raise ValueError('Média não positiva no diagnóstico')
    # Sem o termo estelar na regressão de média, sua amplitude seria
    # interpretada como a amplitude de intrusos (teste da restrição).
    z = g/mu
    q = ((y-mu)**2-y/e)/(v*mu**2)
    peso = (v/(v+1/(e*mu)))**2
    xc = z-np.average(z, weights=peso)
    def escore(p):
        forma = (1-p*z)**2
        return (peso*xc)@(q-forma*((peso@q)/(peso@forma)))
    p = brentq(escore, -.5, .99/z.max())
    A = (peso@q)/(peso@(1-p*z)**2)
    return dict(p_media=b[-1], p_var=p, A_var=A, escore_zero=escore(0)/(peso@xc**2))
