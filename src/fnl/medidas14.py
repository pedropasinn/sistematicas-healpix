"""Projeção antes de recombinar as campanhas. Células (pixel 32, campanha do filho 64)."""
import numpy as np
import healpy as hp
from src.fnl import PAIRS
from src.fnl.bandas import Bandas
from src.fnl.rodada14 import P,REG
from src.fnl.naolinear12 import modelos
from src.fnl.territorios12 import harmonicos


def somar(y,j):
    """Soma o primeiro eixo, incluindo pixels repetidos na fronteira."""
    return np.column_stack([np.bincount(j,v) for v in y.T])


def ortho(x,w):
    """Inclui monopolo. Remove apenas colunas numericamente redundantes."""
    x=x-np.average(x,axis=0,weights=w)
    x=x/np.maximum(x.std(0),1.e-12)
    X=np.column_stack([np.ones(len(w)),x])
    a=np.sqrt(w[:,None])
    u,s,_=np.linalg.svd(X*a,full_matrices=False)
    q=u[:,s>s.max()*1.e-9]/a
    np.testing.assert_allclose(q.T@(w[:,None]*q),np.eye(q.shape[1]),atol=1.e-10)
    return q


class Medidas:
    def __init__(self,t,g):
        self.b=b=Bandas(g[32],t["taxa"])
        self.pai=j=t["pai"]
        self.reg=reg=t["reg"]
        self.w=w=np.bincount(t["j"],t["fpix"])/64
        np.testing.assert_allclose(np.bincount(j,w),b.f)
        extra=modelos(t)[1]["mista"]
        X=np.column_stack([t["s"],*extra])
        assert X.shape[1]==35
        local=somar(t["fpix"][:,None]*X,t["j"])/(64*w[:,None])
        global32=somar(w[:,None]*local,j)/b.f[:,None]
        np.testing.assert_allclose(global32[:,:18],b.r["s"],atol=1e-10)
        self.proj={}
        self.shot={}
        self.postos={}
        self.locais={}
        for p in (16,18,35):
            for k in range(3):
                m=reg==k
                self.locais[k,p]=ortho(local[m,:p],w[m])
        for nome,p in zip(P["mapas"],(0,16,18,21,35,18,35)):
            if nome.startswith("r"):
                modos=[]
                for k in range(3):
                    u=self.locais[k,p]
                    q=np.zeros((len(w),u.shape[1]))
                    q[reg==k]=u
                    modos.append(q)
                q=np.column_stack(modos)
            else:
                q=ortho(global32[:,:p],b.f)[j]
            self.postos[nome]=q.shape[1]
            h=b.alm(somar(w[:,None]*q,j))
            self.proj[nome]=(q,h)
            tr=np.array([np.sum(abs(h[s])**2)/n for s,n in zip(b.sel,b.nl)])
            self.shot[nome]=(b.omega*w.sum()/(b.f@b.f)-tr[:,None])*np.diag(1/b.mu)[tuple(PAIRS.T)]
            if nome in b.N:
                np.testing.assert_allclose(self.shot[nome],b.N[nome],atol=1e-15)
        self.baixas={}
        Y=harmonicos(b.h)
        for k in range(3):
            m=reg==k
            y=Y[j[m]]
            sky=(w[m]@w[m])/hp.nside2npix(32)
            for p in (16,18):
                X=self.locais[k,p]
                z=y-X@(X.T@(w[m,None]*y))
                self.baixas[k,p]=z,sky

    def medir(self,n):
        """n em (céu,célula,bin). Saída em (céu,método,banda,par)."""
        b=self.b
        y=n.transpose(1,0,2).reshape(len(self.w),-1)/np.tile(b.mu,len(n))
        a=b.alm(somar(y,self.pai))
        return np.stack([b.pot(a-h@(q.T@y))-self.shot[k]
                         for k,(q,h) in self.proj.items()],axis=1)

    def decompor(self,n):
        """Bin 1 em (céu,cenário,célula). Resultados por cenário, região e banda."""
        res=np.empty((*n.shape[:2],3,2,5))
        for k in range(3):
            m=self.reg==k
            y=n[:,:,m]/self.b.mu[0]
            alms={}
            for p in (16,18):
                z,sky=self.baixas[k,p]
                alms[p]=y@z
            for l,s in enumerate((slice(0,21),slice(21,60))):
                a=alms[16][:,:,s]
                d=alms[18][:,:,s]-a
                norm=sky*a.shape[-1]
                def pot(u):
                    return (u*u).sum(-1)/norm
                def ruido(p):
                    z=self.baixas[k,p][0][:,s]
                    return np.sum(self.w[m,None]*z**2)/norm/self.b.mu[0]
                res[:,:,k,l]=np.stack([pot(a)-ruido(16),pot(a+d)-ruido(18),
                    pot(d),2*(a*d).sum(-1)/norm,np.full(n.shape[:2],ruido(16)-ruido(18))],axis=-1)
        np.testing.assert_allclose(res[...,1]-res[...,0],res[...,2:].sum(-1),atol=1.e-15)
        return res
