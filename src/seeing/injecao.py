"""Contaminação de contagens por duas populações marcadas em m_z."""
import numpy as np
from src import populacao as P


def amostra(t):
    c = P.ler_catalogo(t)
    m = t["m"]
    sel = m[c["pix"]]
    j = np.cumsum(m)[c["pix"][sel]]-1
    fraca = c["z"][sel]>=np.median(c["z"])
    fracas = np.bincount(j, weights=fraca, minlength=m.sum())
    return c, sel, j, fraca, fracas


def superficies(t,fracas):
    """Estima taxas de fracas e brilhantes. Igualar exatamente margens dos quintis."""
    from scipy.optimize import root
    f = t["fpix"][t["m"]]
    n = t["n"][t["m"]]
    bases, qs = [], []
    for v in t["visitas"].T:
        q,_ = P.quintis(v,f)
        qs.append(q)
        centros = np.bincount(q,f*v)/np.bincount(q,f)
        x = np.interp(v,centros,np.arange(5))
        bases.append(np.maximum(1-abs(x[:,None]-np.arange(5)),0))
    qr,qz = qs
    X = np.c_[np.ones(len(n)),bases[0][:,1:],bases[1][:,1:]]
    cel = 5*qr+qz
    a = np.bincount(cel,f)
    assert a.min()>0
    def margem(v):
        return np.r_[v.sum(),np.bincount(qr,v)[1:],np.bincount(qz,v)[1:]]
    def taxa(h):
        alvo = margem(h)
        def res(b):
            return margem(f*np.exp(X@b))/alvo-1
        sol = root(res,np.r_[np.log(h.sum()/f.sum()),np.zeros(8)])
        assert sol.success and np.max(abs(res(sol.x)))<1e-7
        return np.exp(X@sol.x), (np.bincount(cel,h)/a)[cel]
    taxas = np.array([taxa(fracas),taxa(n-fracas)])/(n.sum()/f.sum())
    return qs, dict(suave=taxas[:,0], celulas=taxas[:,1])


def injetar(n,d,f,media,p,taxas,i):
    """Separa a Poisson limpa em dois processos, desbasta e superpõe por classe."""
    rng = np.random.default_rng(63000+i)
    fracas = rng.binomial(n,p)
    saida = {}
    for nome,par in taxas.items():
        y = []
        for h,prop,s in zip((fracas,n-fracas),(p,1-p),par):
            extra = media*f*(1+d)*np.maximum(s-prop,0)
            y.append(rng.binomial(h,np.minimum(s/prop,1))+rng.poisson(extra))
        saida[nome] = (y[0]+y[1],y[0])
    return saida
