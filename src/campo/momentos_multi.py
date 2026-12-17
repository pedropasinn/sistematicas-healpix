"""Inferência por momentos fatoriais correlacionados entre bins de photo-z.

A matriz de covariância é estimada em cada céu por exclusão de blocos comuns,
incluindo o reajuste da média. Não recebe campos latentes nem os rótulos.
"""
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq


class Momentos:
    def __init__(self,e,v,g,x,blocos):
        self.ind=np.argsort(blocos)
        self.inicio=np.r_[0,np.flatnonzero(np.diff(blocos[self.ind]))+1]
        self.e,self.v,self.g=e,v,g
        self.w=1/(v+1/e)
        self.x=x
        self.W=np.stack([self.w**2*v,self.w**2*v*(g-1)],axis=1)
        self.gram=self.matriz(self.w)
        self.sq=np.stack([self.matriz(w) for w in self.W.T],axis=1)
        self.modelo=np.stack([self.matriz(w*v) for w in self.W.T],axis=1)
        self.cruz=self.somar((self.W*v[:,None]*g[:,None])[:,:,None]*x[:,None,:])
        self.gg=self.somar(self.W*(v*g**2)[:,None])

    def somar(self,x):
        """Total e todas as exclusões. As entradas compartilham os mesmos blocos."""
        b=np.add.reduceat(x[self.ind],self.inicio,axis=0)
        total=b.sum(0,keepdims=True)
        return np.concatenate((total,total-b))

    def matriz(self,w):
        # Matriz de Gram simétrica por bloco, sem tensor N x K x K.
        x=self.x[self.ind]
        fim=np.r_[self.inicio[1:],len(x)]
        wx=x*w[self.ind,None]
        b=np.array([x[i:f].T@wx[i:f] for i,f in zip(self.inicio,fim)])
        total=b.sum(0,keepdims=True)
        return np.concatenate((total,total-b))

    def medir(self,n,razao):
        y=n/self.e
        b=self.somar(self.x*(y*self.w)[:,None])
        beta=np.linalg.solve(self.gram,b[:,:,None])[:,:,0]
        def quad(M):
            return np.einsum('bi,bkij,bj->bk',beta,M,beta)
        def lin(m):
            return np.einsum('bi,bki->bk',beta,m)
        yx=self.somar((self.W*y[:,None])[:,:,None]*self.x[:,None,:])
        sinal=self.somar(self.W*(y**2-y/self.e)[:,None])-2*lin(yx)+quad(self.sq)
        # Modelo = A [B0 + p B1 + p² B2], integrando a geometria observada.
        termos=np.stack((sinal,quad(self.modelo),-2*razao*lin(self.cruz),
                         razao**2*self.gg),axis=2)
        return termos/termos[:,0,1,None,None]


def ajustar(termos,prior=None,fixar=False):
    """Quase-verossimilhança gaussiana nos momentos. Integral analítica em A."""
    obs=termos[0,:,0]
    if fixar:
        p=np.zeros(1)
    elif prior is None:
        p=np.linspace(-.10,.15,2501)
    else:
        mu,sd=prior
        p=np.linspace(max(0.,mu-9*sd),min(.15,mu+9*sd),601)
    t=termos[0,:,1:]@np.stack([np.ones_like(p),p,p**2])
    # Começa em p=0, A=1. Reestima a covariância no máximo preliminar.
    b=len(termos)-1
    ab=np.array([1.,-1.,0.,0.])
    for etapa in range(2):
        q=termos[1:]@ab
        cov=np.atleast_2d(np.cov(q.T,ddof=0))*(b-1)
        iw=np.linalg.inv(cov)
        tp=t.T@iw
        prec=np.sum(tp.T*t,axis=0)
        amp=(tp@obs)/prec
        dif=obs[:,None]-t*amp
        lp=-.5*(np.sum(dif*(iw@dif),axis=0)+np.log(prec))
        if prior is not None and not fixar:
            lp-=.5*((p-mu)/sd)**2
        j=lp.argmax()
        ab=np.array([1.,-amp[j],-amp[j]*p[j],-amp[j]*p[j]**2])
    w=np.exp(lp-lp.max())
    w/=w.sum()
    a=w@amp
    pm=w@p
    dp=np.sqrt(w@(p-pm)**2)
    da=np.sqrt(w@((amp-a)**2+1/prec))
    cor=w@((amp-a)*(p-pm))/(da*dp) if dp else np.nan
    def perc(q):
        return brentq(lambda z:w@ndtr((z-amp)*np.sqrt(prec))-q,amp.min()-1,amp.max()+1)
    lo,hi=perc(.16),perc(.84)
    return dict(A=a,p=pm,sd_p=dp,dp_A=da,corr=cor,lo=lo,hi=hi,largura=(hi-lo)/2,
                cobre=int(lo<=1<=hi),chi2=(dif[:,j]@iw)@dif[:,j],blocos=b)
