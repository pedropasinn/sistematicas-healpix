"""Estatísticas por banda em céu cortado. A projeção é linear e a resposta reaparece no modelo."""
import numpy as np
import healpy as hp
from src.fnl import EDGES,PAIRS,NS,METODOS
from src import vazamento as V


class Bandas:
    def __init__(self,r,taxa):
        self.r=r
        self.ns=r["nside"]
        self.h=r["hpix"]
        f=self.f=r["fpix"]
        self.mu=taxa*(256/self.ns)**2
        self.sky=f@f/hp.nside2npix(self.ns)
        self.omega=hp.nside2pixarea(self.ns)
        self.lmax=int(EDGES[-1]-1)
        l,m=hp.Alm.getlm(self.lmax)
        self.sel=[]
        self.nl=[]
        for a,b in zip(EDGES,EDGES[1:]):
            sel=(l>=a)&(l<b)
            self.sel.append(np.flatnonzero(sel))
            self.nl.append((b*b-a*a)*self.sky)
        self.mw=np.sqrt(1.+(m>0))
        x=r["s"]-np.average(r["s"],axis=0,weights=f)
        self.x=np.column_stack([np.ones(len(f)),x/x.std(0)])
        self.d=V.dobras(r,8)
        self.g=self.x.T@(f[:,None]*self.x)
        self.harm=self.alm(f[:,None]*self.x)
        self.proj={}
        self.folds={}
        for p in (16,18):
            self.proj[p]=np.linalg.inv(self.g[1:p+1,1:p+1])
            for j in range(5):
                tr=(self.d!=j)&(self.d!=(j+1)%5)
                z=self.x[tr,:p+1]
                self.folds[p,j]=np.linalg.solve(z.T@(f[tr,None]*z),z.T)
        self.N=self.ruido()

    def alm(self,v):
        """Colunas em pixels -> coeficientes com multiplicidade de m incluída."""
        m=np.zeros(hp.nside2npix(self.ns))
        out=np.empty((len(self.mw),v.shape[1]),complex)
        for j,a in enumerate(v.T):
            m[self.h]=a
            out[:,j]=hp.map2alm(m,lmax=self.lmax,iter=0,pol=False)
        return out*self.mw[:,None]

    def ruido(self):
        # Traço de P N P^T por banda com P projetor por área, N=diag(1/(mu f)).
        out={}
        for p in (0,16,18):
            v=self.harm[:,:p+1]
            g=np.linalg.inv(self.g[:p+1,:p+1])
            out[p]=np.array([np.sum((v[s]@g)*v[s].conj()).real/n for s,n in zip(self.sel,self.nl)])
        m=self.omega*self.f.sum()/(self.f@self.f)
        base=(m-out[0][:,None,None])*np.diag(1/self.mu)
        ruido={"bruto":base}
        for p in (16,18):
            ruido["p"+str(p)]=(m-out[p][:,None,None])*np.diag(1/self.mu)
            ruido["c"+str(p)]=base-(out[p]-out[0])[:,None,None]/self.mu.sum()
        i,j=PAIRS.T
        return {k:v[:,i,j] for k,v in ruido.items()}

    def pesos(self,n,p):
        pred=np.empty_like(n,dtype=float)
        for j in range(5):
            tr=(self.d!=j)&(self.d!=(j+1)%5)
            te=self.d==j
            y=n[tr]
            b=(self.folds[p,j]@y)*(self.f[tr].sum()/y.sum(0))
            pred[te]=self.x[te,:p+1]@b
        return 1/np.maximum(pred,.05)

    def pot(self,a):
        """a possui quatro bins contíguos para cada céu."""
        i,j=PAIRS.T
        out=[]
        for sel,n in zip(self.sel,self.nl):
            u=a[sel].reshape(len(sel),-1,4)
            v=np.einsum("kbi,kbj->bij",u,u.conj()).real/n
            out.append(v[:,i,j])
        return np.stack(out,axis=1)

    def medir(self,cont):
        """cont em (céu,pixel,bin). Saída (céu,método,banda,par)."""
        n=cont.transpose(1,0,2).reshape(len(self.f),-1).astype(float)
        mu=np.tile(self.mu,len(cont))
        # A média é projetada em cada bin, inclusive quando os coeficientes são comuns.
        y=n/mu
        y-=self.f[:,None]*(y.sum(0)/self.f.sum())
        a=self.alm(y)
        res={"bruto":self.pot(a)-self.N["bruto"]}
        rhs=self.x[:,1:].T@y
        i,j=PAIRS.T
        for p in (16,18):
            b=self.proj[p]@rhs[:p]
            comum=np.average(b.reshape(p,-1,4),weights=self.mu,axis=-1)
            for k,beta in [("p"+str(p),b),("c"+str(p),np.repeat(comum,4,axis=1))]:
                ac=a-self.harm[:,1:p+1]@beta
                res[k]=self.pot(ac)-self.N[k]
            w=self.pesos(n,p)
            barra=(w*n).sum(0)/self.f.sum()
            peso=n*w/barra-self.f[:,None]
            ap=self.alm(peso)
            shot=self.omega*((n*w**2).sum(0)/barra**2)/(self.f@self.f)
            res["peso"+str(p)]=self.pot(ap)-shot.reshape(-1,4)[:,None,i]*(i==j)
        return np.stack([res[k] for k in METODOS],axis=1)


def estatisticas(bandas,raw):
    shape=raw.shape[:-2]
    n=raw.reshape(-1,*raw.shape[-2:])
    pai=bandas[32].r["pai"]
    m=len(bandas[32].h)
    low=np.array([[np.bincount(pai,v,minlength=m) for v in a.T] for a in n]).transpose(0,2,1)
    s=np.stack([bandas[32].medir(low),bandas[64].medir(n)],axis=1)
    return s.reshape(*shape,*s.shape[1:])
