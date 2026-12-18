"""Controles baratos dos diagnósticos, do bootstrap e do transporte conjunto."""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from c11_orbita import atualizar
from c11_diagnostico import diagnostico
from c11_criterios import resumo,PRI,FAM,TAM
from c8_resumir_gpu import rhat


def checar_ess():
    rng=np.random.default_rng(384)
    x=rng.normal(size=(10000,4))
    assert .9<diagnostico(x)[1]/x.size<1.1
    for i in range(1,len(x)):
        x[i]+=.8*x[i-1]
    assert .8<diagnostico(x)[1]/x.size*9<1.2
    for y in [x,np.maximum(x,0.),np.abs(x)]:
        np.testing.assert_allclose(diagnostico(y)[0],rhat(y))
    assert np.isnan(diagnostico(x*0)[0])
    assert np.isinf(diagnostico(x*0+np.arange(4))[0])
    print('ESS e R-hat OK')


def checar_criterios():
    rng=np.random.default_rng(197)
    rows=[]
    for ns,n in TAM.items():
        x=rng.normal(1,.015,n)
        for prior in PRI:
            for fam in FAM:
                for i in range(n):
                    rows.append(dict(ns=ns,fam=fam,prior=prior,i=i,A=x[i]+.003*(prior=='calibrado'),
                        largura=.01*(1+(prior=='misto')),cobre=1,p=.03,corr=.7,bulk_A=100,
                        bulk_p=70,tail_A=70,tail_p=70,rh_A=1.,rh_p=1.,rh_efetiva=1.,bulk_efetiva=200))
    r,d=resumo(pd.DataFrame(rows))
    assert len(d)==9 and len(r)==18
    for k in ['','_lo','_hi']:
        np.testing.assert_allclose(d['delta'+k],.003,atol=1.e-12)
        np.testing.assert_allclose(d['razao'+k],.5)
    print('Reamostragem pareada OK')


def checar_orbita(prior):
    # Quadratura em log s e p no espaço da órbita, com e sem massa discreta.
    rng=np.random.default_rng(4231)
    K=512
    g=np.array([.4,1.,1.6,1.,1.])[:,None]
    e=np.full_like(g,300.)
    u=np.array([.32,-.27,.07,.12,-.17])[:,None]
    v=.03
    n=np.rint(e*(np.exp(u-.03-.05*g)+.05*g))
    mu,sd=.041,.012
    gg=200.
    base=.02
    x,w=np.polynomial.legendre.leggauss(180)
    h=x*np.log(2.)
    p=.075*(x+1)
    wt=w*.075
    if prior=='misto':
        p=np.r_[0,p]
        wt=np.r_[.15,wt]
    S=np.exp(h[:,None])
    T=np.exp(u[:,:,None]*S-p*g[:,:,None]-v*S*S)+p*g[:,:,None]
    lp=(n[:,:,None]*np.log(T)-e[:,:,None]*T).sum(0)+h[:,None]-.5*gg*(base-p/S)**2
    if prior=='calibrado':
        lp-=.5*((p-mu)/sd)**2
    lp+=np.log(w[:,None]*wt)
    pdf=np.exp(lp-logsumexp(lp))
    real=np.array([(pdf*S**2).sum(),(pdf*p).sum(),(pdf*(p==0)).sum()])
    p=np.zeros(K)
    a=np.ones(K)
    z=u+np.zeros(K)
    hist=[]
    for k in range(350):
        pg=gg*(np.sqrt(a)*base-p)
        z,a,p,ok=atualizar(z,a,p,e,g,v,n,pg,gg,mu,sd,prior,rng.random((3,K)),rng.normal(size=K))
        if k>=50:
            hist.append([a,p,p==0])
    np.testing.assert_allclose((z+p*g)/np.sqrt(a),np.broadcast_to(u,z.shape),atol=1.e-12)
    lotes=np.mean(hist,axis=0)
    media=lotes.mean(1)
    erro=lotes.std(1)/np.sqrt(K)
    print(prior,'exato',real,'MCMC',media,'EP',erro)
    assert np.all(abs(real-media)<6*erro+1.e-5)


if __name__=='__main__':
    checar_ess()
    checar_criterios()
    for prior in PRI:
        checar_orbita(prior)
