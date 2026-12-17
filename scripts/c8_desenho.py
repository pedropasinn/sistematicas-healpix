"""Rotular mocks independentes nos pontos com espectroscopia DESI utilizável.

Para uma intensidade estelar pG e galáxias de intensidade média 1-p, as
chances de ser estrela dadas as posições são p G/(1-p). O centro e o erro
são inferidos dos rótulos, sem informar a fração injetada ao ajustador.
"""
from c8_ambiente import OUT,CACHE
from c8_conjunta import resumir
from src.campo.momentos_multi import ajustar
import healpy as hp
import numpy as np
import pandas as pd
from scipy.optimize import brentq


def estimar(g,n,s,bloco,sis):
    def taxa(p):
        return p*g/(1-p+p*g)
    mu=brentq(lambda p:n@taxa(p)-s.sum(),0.,.15)
    t=taxa(mu)
    info=n@(g/(1-mu+mu*g)**2)
    infl=np.bincount(bloco,s-n*t)/info
    ep=np.sqrt(infl@infl)
    return mu,np.hypot(ep,sis),ep


def rotular():
    ref=pd.read_csv(OUT/'pureza.csv').iloc[0]
    with np.load(CACHE/'rotulos1.npz') as z:
        ix=z['linhas'][(z['ZWARN']==0)&(z['COADD_FIBERSTATUS']==0)]
    with np.load(CACHE/'alvos1.npz') as z:
        pix=z['pix'][ix]
    with np.load(CACHE/'mapas.npz') as z:
        h=z['hpix']
        g=z['estrelas'].astype(float)
        g/=np.average(g,weights=z['fpix'])
    pai=hp.ring2nest(256,h)//16
    id0,sel=np.unique(pai,return_index=True)
    n=np.bincount(pai[pix],minlength=49152)[id0]
    ok=n>0
    g,n,b=g[sel][ok],n[ok],id0[ok]//64
    assert n.sum()==ref.nspec
    sis=np.hypot(.0005,ref.sis)
    linhas=[]
    for i in range(50):
        for fam in ('limpo','nao_linear','aditiva','gemeo'):
            p=.03 if fam=='aditiva' else 0.
            s=np.random.default_rng([888,i]).binomial(n,p*g/(1-p+p*g))
            mu,sd,ep=estimar(g,n,s,b,sis)
            linhas.append(dict(i=i,familia=fam,n=n.sum(),nstar=s.sum(),bruto=s.sum()/n.sum(),
                               mu=mu,sd=sd,ep=ep))
    z=pd.DataFrame(linhas)
    z.to_csv(OUT/'rotulos_simulados.csv',index=False)
    print(z.groupby('familia').agg({'bruto':'mean','mu':['mean','std'],'sd':'mean'}))
    return z.set_index(['familia','i'])


if __name__=='__main__':
    pr=rotular()
    dados=[]
    for ns in (64,128):
        arqs=[np.load(OUT/f'multi/estat{ns}_{j}.npz') for j in range(4)]
        for i in range(50 if ns==64 else 32):
            for fam in ('limpo','nao_linear','aditiva','gemeo'):
                for nb in ([1] if fam=='gemeo' else [1,4]):
                    t=np.concatenate([arq[f'{fam}{i}'] for arq in arqs[:nb]],axis=1)
                    prior=pr.loc[(fam,i)]
                    r=ajustar(t,(prior.mu,prior.sd))
                    dados.append(dict(ns=ns,bins=nb,prior='desenho',familia=fam,i=i,**r))
        for arq in arqs:
            arq.close()
    t=pd.read_csv(OUT/'conjunta.csv')
    conj=pd.concat([t[t.prior=='nulo'],pd.DataFrame(dados)])
    conj.to_csv(OUT/'desenho.csv',index=False)
    r=resumir(conj)
    r.to_csv(OUT/'resumo_desenho.csv',index=False)
    print(r.to_string(index=False))
