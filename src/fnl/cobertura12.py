"""Perfil de A e f_NL e calibração pontual da razão de verossimilhanças."""
import numpy as np
from src.fnl import EDGES, PAIRS
from src.fnl.ajuste import GRID,janela
from src.seeing.espectro import marginalizar

def transformar(x,mu,shot,raiz):
    """Transformação fixa, incluindo o ruído projetado nos autos de ℓ 2–7."""
    if not raiz:
        return x
    sel=(EDGES[:-1,None]<8)&(PAIRS[:,0]==PAIRS[:,1])[None,:]
    y=x.copy()
    a=(mu+shot)[sel]
    assert a.min()>0
    y[...,sel]=mu[sel]+3*a*(np.cbrt((x[...,sel]+shot[sel])/a)-1)
    return y


def perfil12(cal,test,shot,k,*,extra=None,raiz=False,movel=False,ncov=256,
             inicio=2,autos=False,shrink=.2,pop=True,bin_auto=None):
    """cal: semente × 3 injeções × banda × par, test: céu × banda × par."""
    mu=cal.mean(0)
    idx=(EDGES[:-1,None]>=inicio)&(np.arange(len(PAIRS))[None,:]<k)
    if autos:
        idx &= (PAIRS[:,0]==PAIRS[:,1])[None,:]
    if bin_auto is not None:
        idx &= (PAIRS==bin_auto).all(axis=1)[None,:]
    grupo=np.where(idx)[0]
    kernel=shrink+(1-shrink)*(grupo[:,None]==grupo[None,:])
    def trans(x):
        return transformar(x,mu[0],shot,raiz)[...,idx]
    base=trans(cal)
    h=base.mean(0)
    # Derivada em A no ponto 1. Para a variável original a relação é exata.
    if raiz:
        slope=(trans(mu*1.0001)-trans(mu*.9999))/.0002
    else:
        slope=h.copy()
    todos=base[:,0]
    if ncov>len(cal):
        assert not movel
        todos=np.concatenate([todos,trans(extra)])
    assert len(todos)>=ncov
    cov=np.cov(todos[:ncov].T)*kernel
    std=np.sqrt(cov.diagonal())
    if movel:
        cov=np.stack([np.cov(d.T)*kernel for d in base[:ncov].transpose(1,0,2)])
    stdmat=std[:,None]*std[None,:]
    if pop:
        t,J=janela(mu[0])
        ii=idx.ravel()
        # A derivada da transformação vale 1 no pivô mu[0].
        off,C=marginalizar(np.zeros(len(std)),cov/stdmat,t[ii]/std,J[np.ix_(ii,ii)]/stdmat,sigma=1.)
    else:
        off,C=0.,cov/stdmat
    x=trans(test)/std-off
    u=GRID[:,None]/25.
    def avaliar(s):
        return (s[0]+.5*u*(s[1]-s[2])+.5*u**2*(s[1]+s[2]-2*s[0]))/std
    H=avaliar(h)
    D=avaliar(slope)
    if movel:
        w=np.minimum(abs(u),1)[:,:,None]
        M=(1-w)*C[0]+w*np.where(u[:,:,None]>=0,C[1],C[2])
        I=np.linalg.inv(M)
        sig,ld=np.linalg.slogdet(M)
        assert np.all(sig>0)
        i,j=np.triu_indices(len(std))
        Q=I[:,i,j]*(1.+(i!=j))
        yy=np.empty((len(x),len(GRID)))
        for a in range(0,len(x),200):
            z=x[a:a+200]
            yy[a:a+200]=(z[:,i]*z[:,j])@Q.T
        B=np.einsum("gij,gj->gi",I,D)
        U=np.einsum("gij,gj->gi",I,H)
    else:
        I=np.linalg.inv(C)
        ld=np.linalg.slogdet(C)[1]
        yy=np.sum((x@I)*x,1)[:,None]
        B=D@I
        U=H@I
    den=(D*B).sum(1)
    num=x@B.T-(H*B).sum(1)
    a=np.clip(num/den,-.85,1.6)
    chi=yy-2*(x@U.T)+(H*U).sum(1)+ld+a*(a*den-2*num)
    assert np.isfinite(chi).all()
    return chi,1+a


def estimar(chi,A,verdade=0):
    j=chi.argmin(1)
    i=np.arange(len(chi))
    delta=chi-chi[i,j,None]
    return dict(f=GRID[j],A=A[i,j],lr=delta[:,np.searchsorted(GRID,verdade)],
                borda=(j==0)|(j==len(GRID)-1))


def calibrar(lr,p=.68):
    posto=int(np.ceil(p*(len(lr)+1)))
    return float(np.sort(lr)[posto-1])


def resumo(x,corte,verdade=0):
    f=x["f"]
    sigma=f.std(ddof=1)
    return dict(n=len(f),media=f.mean(),sigma=sigma,vies=f.mean()-verdade,
                z=(f.mean()-verdade)/sigma,ep=sigma/np.sqrt(len(f)),
                cobertura=(x["lr"]<=1).mean(),corte=corte,
                calibrada=(x["lr"]<=corte).mean(),A=x["A"].mean(),
                q68=np.quantile(x["lr"],.68),borda=x["borda"].sum())


def separar(x,s):
    return {k:v[s] for k,v in x.items()}
