"""Teste de escala independente de Vecchia e do HMC. Mesmo céu, máscara e janela por resolução."""
from pathlib import Path
import numpy as np
import pandas as pd
import healpy as hp

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'saidas/c11'
C8=ROOT/'saidas/c8'
MOCK=ROOT/'saidas/mocks/bin1'
BANDS=[(20,59),(60,99),(100,139),(140,179),(180,239),(240,299),(300,359),
       (360,479),(480,599),(600,719),(20,139),(180,359)]


def medida(ns):
    f=np.load(C8/f'entrada/ns{ns}.npz')
    h,e,g,x=[f[k] for k in ('hpix','e','g','x')]
    est=np.load(C8/'formas.npz')
    geo=np.load(MOCK/'geometria.npz')
    np.testing.assert_array_equal(geo['hpix'],est['hpix'])
    lookup=np.full(hp.nside2npix(ns),-1)
    lookup[hp.ring2nest(ns,h)]=np.arange(len(h))
    idx=lookup[hp.ring2nest(256,geo['hpix'])//((256//ns)**2)]
    assert idx.min()>=0
    area=np.bincount(idx,geo['fpix'])
    emp=np.bincount(idx,geo['fpix']*est['g'][0])/area
    np.testing.assert_allclose(e/e.sum(),area/area.sum())
    emp/=np.average(emp,weights=e)
    X=np.c_[np.ones(len(e)),x,g]
    root=np.sqrt(e)
    U,s,_=np.linalg.svd(root[:,None]*X,full_matrices=False)
    U=U[:,s>s[0]*1e-9]
    lmax=3*ns-1
    ell=np.arange(lmax+1)
    mapa=np.zeros(hp.nside2npix(ns))
    omega=4*np.pi/len(mapa)
    def cl(v):
        mapa[h]=v
        return hp.alm2cl(hp.map2alm(mapa,lmax=lmax,iter=0,pol=False))
    # E[Cl(ruído projetado)] para Poisson com intensidade proporcional à exposição.
    shot=omega**2*e.sum()/(4*np.pi)-sum(cl(root*u) for u in U.T)
    def calcular(n,p=0.,molde=g):
        b=n.sum()/e.sum()
        y=(n-p*e*molde)/root
        r=root*(y-U@(U.T@y))
        return (cl(r)-b*shot)/(b-p)**2
    mocks=[]
    for i in range(50):
        with np.load(MOCK/f'mock_{i:04d}.npz') as sky:
            n=np.bincount(idx,sky['n_limpo'])
        if i==0:
            np.testing.assert_array_equal(n,f['n'][:,0,0])
        mocks.append(calcular(n))
    p=pd.read_csv(C8/'pureza.csv').iloc[0]
    real=f['real']
    casos={'zero':calcular(real),'gaia':calcular(real,p.p),'empirica':calcular(real,p.p,emp),
           'mais3':calcular(real,p.p+3*p.sd,emp),'alta':calcular(real,.03,emp)}
    np.savez(OUT/f'espectros{ns}.npz',mocks=mocks,shot=shot,**casos)
    dados=[]
    for a,b in BANDS:
        if b>lmax:
            continue
        w=(2*ell+1)*((ell>=a)&(ell<=b))
        w=w/w.sum()
        ref=np.array(mocks)@w
        mu=ref.mean()
        real={k:v@w/mu for k,v in casos.items()}
        dados.append(dict(ns=ns,lmin=a,lmax=b,**real,dp=ref.std(ddof=1)/mu,
                          sn=mu/(shot@w),ref=mu,ruido=shot@w,**{f'm{i}':v/mu for i,v in enumerate(ref)}))
    return dados


def main():
    rows=[]
    for ns in (64,128,256):
        rows.extend(medida(ns))
        print(pd.DataFrame(rows).iloc[:,:10].round(5).to_string(index=False),flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'bandas.csv',index=False)
    cols=[f'm{i}' for i in range(50)]
    def sel(ns,a,b):
        return df[(df.ns==ns)&(df.lmin==a)&(df.lmax==b)].iloc[0]
    diferencas=[]
    for (a,b),group in df.groupby(['lmin','lmax']):
        for x,y in [(64,128),(128,256),(64,256)]:
            if not {x,y}.issubset(group.ns):
                continue
            d=sel(y,a,b)-sel(x,a,b)
            diferencas.append(dict(ns0=x,ns1=y,baixa=f'{a}-{b}',alta=f'{a}-{b}',
                                  delta=d.gaia,ep=d[cols].std(),delta_emp=d.empirica))
    for ns in (128,256):
        d=sel(ns,180,359)-sel(ns,20,139)
        diferencas.append(dict(ns0=ns,ns1=ns,baixa='20-139',alta='180-359',
                              delta=d.gaia,ep=d[cols].std(),delta_emp=d.empirica))
    pd.DataFrame(diferencas).to_csv(OUT/'diferencas.csv',index=False)


if __name__=='__main__':
    main()
