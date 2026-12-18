"""Inversão no suporte simulado. A grade intermediária é apenas descritiva."""
import numpy as np
from src.fnl.rodada14 import OUT,P
from src.fnl.ajuste import GRID
from src.fnl.cobertura12 import perfil12,calibrar

F=np.array(P["f"])
NOS=np.searchsorted(GRID,F)
SUP=(GRID>=F.min())&(GRID<=F.max())
NC=P["cal"]
NT=P["teste"]
N=NC+NT


def ler(chave):
    saida=[]
    for p in range(12):
        with np.load(OUT/f"bandas/{p:02}.npz") as a:
            seed=P["inicio"]+np.arange(len(F))[:,None]*P["passo_seed"]+np.arange(24*p,24*p+24)
            np.testing.assert_array_equal(a["seed"],seed.ravel())
            y=a[chave]
            saida.append(y.reshape(len(F),24,*y.shape[1:]))
    z=np.concatenate(saida,axis=1)
    assert z.shape[1]==N
    if chave=="y":
        assert np.isnan(z[:,:NC,1:]).all() and np.isfinite(z[:,:,0]).all() and np.isfinite(z[:,NC:]).all()
    else:
        assert np.isfinite(z).all()
    return z


def perfil(y,m):
    with np.load(OUT/"treino.npz") as a:
        c,A=perfil12(a["cal"][:,:,m],y.reshape(-1,7,10),a["shot"][m],10,
                     extra=a["extra"][:,m],ncov=512)
    return c.reshape(*y.shape[:-2],-1),A.reshape(*y.shape[:-2],-1)


def criticos(c):
    # Primeira dimensão = verdade, segunda = semente de corte.
    assert c.shape==(len(F),NC,len(GRID))
    return np.array([calibrar(u[:,k]-u.min(1)) for k,u in zip(NOS,c)])


def inverter(c,q):
    lr=c-c.min(axis=-1,keepdims=True)
    teste=lr[...,SUP]-np.interp(GRID[SUP],F,q)
    ok=teste<=0
    nos=lr[...,NOS]<=q
    np.testing.assert_array_equal(ok[...,np.searchsorted(GRID[SUP],F)],nos)
    n=ok[...,0].astype(int)+np.sum(ok[...,1:]&~ok[...,:-1],axis=-1)
    return nos,teste,n


def intervalos(teste):
    """Interpola as passagens por zero sem juntar ilhas de aceitação."""
    x=GRID[SUP]
    y=teste
    def cruz(i):
        return float(x[i]+(x[i+1]-x[i])*y[i]/(y[i]-y[i+1]))
    ok=y<=0
    ini=np.flatnonzero(ok&np.r_[True,~ok[:-1]])
    fim=np.flatnonzero(ok&np.r_[~ok[1:],True])
    return [(cruz(i-1) if i else float(x[0]),cruz(j) if j<len(x)-1 else float(x[-1]))
            for i,j in zip(ini,fim)]
