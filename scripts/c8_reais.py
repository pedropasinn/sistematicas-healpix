"""HMC por bin real. Ponte larga seguida de reponderação pelo prior DESI."""
from c8_ambiente import OUT
from src.campo.posterior import Modelo
from src.campo.calibrado import cadeia
from src.campo.momentos_multi import ajustar
from c8_resumir_gpu import rhat
from scipy.special import logsumexp
import argparse
import numpy as np
import pandas as pd

BASE=OUT/'reais'


def modelo(ns,k,forma):
    pasta=OUT/'operadores'/f'bin{k}'/f'ns{ns}'
    m=Modelo(ns,'livre',pasta)
    if forma=='empirica':
        with np.load(pasta/'dados.npz') as z:
            inv=z['inv']
        with np.load(OUT/'formas.npz') as z, np.load(OUT/'cache/mapas.npz') as mp:
            np.testing.assert_array_equal(z['hpix'],mp['hpix'])
            g=z['g'][k-1]
            f=mp['fpix']
        # X conserva a resposta livre a Gaia. Só o molde aditivo muda.
        m.g=np.bincount(inv,g*f)/np.bincount(inv,f)
        m.pg=m.P(m.g)
        m.gg=m.g@m.pg
    return m


def amostrar(ns,k,forma):
    BASE.mkdir(exist_ok=True)
    arq=BASE/f'{forma}_{ns}_{k}.npz'
    if arq.exists():
        return
    m=modelo(ns,k,forma)
    n=np.repeat(m.n[:,None],4,axis=1)
    mu,sd=0.,.004
    if forma!='ponte':
        ref=pd.read_csv(OUT/'pureza.csv').set_index('bin').loc[k]
        mu,sd=ref.p,ref.sd
    ck=arq.with_suffix('.estado')
    tr=cadeia(m,n,np.full(4,mu),np.full(4,sd),[852,ns,k,int(forma!='ponte')],
              512 if ns==64 else 384,128,checkpoint=ck)
    tmp=arq.with_suffix('.tmp.npz')
    np.savez(tmp,tr=tr,v=m.vref,mu=mu,sd=sd)
    tmp.replace(arq)
    ck.unlink(missing_ok=True)
    print(arq,'médias',tr.mean((0,2))[:5],flush=True)


def ler(ns,k,forma,pr):
    ref=pr.loc[k]
    with np.load(BASE/f'{forma}_{ns}_{k}.npz') as f:
        a,p,q,ay,ap,aa,rat,z=f['tr'].transpose(1,0,2)
        A=np.expm1(a*f['v'])/np.expm1(f['v'])
        lw=.5*((p-f['mu'])/f['sd'])**2-.5*((p-ref.p)/ref.sd)**2
        w=np.exp(lw-logsumexp(lw))
    def stats(x):
        b=np.argsort(x.ravel())
        x,w1=x.ravel()[b],w.ravel()[b]
        q=np.interp([.16,.84],np.cumsum(w1)-w1*.5,x)
        return w1@x,*q
    amp,lo,hi=stats(A)
    pm,plo,phi=stats(p)
    medias=(A*w).sum(0)/w.sum(0)
    return dict(ns=ns,bin=k,forma=forma,A=amp,lo=lo,hi=hi,p=pm,plo=plo,phi=phi,
                p_prior=ref.p,sd_prior=ref.sd,ess_pesos=1/np.sum(w*w),
                mc=medias.std(ddof=1)/2,rh_A=rhat(A),rh_p=rhat(p),aceite=ay.mean())


def resultados():
    pr=pd.read_csv(OUT/'pureza.csv').set_index('bin')
    res=[]
    for arq in sorted(BASE.glob('*_*.npz')):
        if arq.stem.endswith('.tmp'):
            continue
        forma,ns,k=arq.stem.split('_')
        res.append(ler(int(ns),int(k),forma,pr))
    df=pd.DataFrame(res)
    if len(df):
        df.to_csv(OUT/'reais_campo.csv',index=False)
        print(df.to_string(index=False))
    linhas=[]
    for ns in (64,128):
        conjunto=[]
        for k in range(1,5):
            with np.load(OUT/f'multi/estat{ns}_{k-1}.npz') as f:
                t=f['real']
                proj=f['projecao']
            for tag,r in [('projecao16',ajustar(proj,fixar=True)),
                          ('livre',ajustar(t)),('DESI',ajustar(t,(pr.loc[k].p,pr.loc[k].sd)))]:
                linhas.append(dict(ns=ns,bin=k,metodo=tag,**r))
            conjunto.append(t)
        # Teste de A comum: preservar as diferentes frações medidas por bin,
        # propagar a incerteza independente em p_k por integração gaussiana
        # linearizada ao redor dos centros DESI.
        p=pr.p.values
        s=pr.sd.values
        y=np.concatenate([u[:,:,0] for u in conjunto],axis=1)
        mod=np.concatenate([u[:,:,1:]@np.array([1.,x,x*x]) for u,x in zip(conjunto,p)],axis=1)
        der=np.zeros((8,4))
        for j,(u,x) in enumerate(zip(conjunto,p)):
            der[2*j:2*j+2,j]=(u[0,:,2]+2*x*u[0,:,3])*s[j]
        a=1.
        for _ in range(3):
            q=y[1:]-a*mod[1:]
            cov=np.cov(q.T,ddof=0)*(len(q)-1)+a*a*(der@der.T)
            z=np.linalg.solve(cov,mod[0])
            var=1/(mod[0]@z)
            a=var*(y[0]@z)
        d=y[0]-a*mod[0]
        linhas.append(dict(ns=ns,bin=0,metodo='DESI_comum',A=a,lo=a-np.sqrt(var),
                           hi=a+np.sqrt(var),chi2=d@np.linalg.solve(cov,d)))
    t=pd.DataFrame(linhas)
    t.to_csv(OUT/'reais_momentos.csv',index=False)
    print(t.to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--ns',type=int,default=64)
    p.add_argument('--bins',type=int,nargs='+')
    p.add_argument('--forma',choices=['ponte','direta','empirica'],default='ponte')
    a=p.parse_args()
    if a.bins:
        for k in a.bins:
            amostrar(a.ns,k,a.forma)
    else:
        resultados()
