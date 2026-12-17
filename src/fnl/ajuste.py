"""Verossimilhança das bandas calibrada em mocks independentes. Datum em unidades de C_ell."""
import numpy as np
from src.fnl import EDGES, PAIRS, ROOT, OUT, F
from src.seeing.espectro import marginalizar

GRID=np.arange(-120.,120.01,.5)


def janela(ref):
    """Frações da janela C6 em relação ao modelo de sinal limpo da área estudada."""
    with np.load(ROOT/"saidas/c6/termo_principal_completo.npz") as j:
        l=j["ell"]
        W=np.array([(l>=a)*(l<b)*(2*l+1.) for a,b in zip(EDGES,EDGES[1:])])
        W/=W.sum(1)[:,None]
        with np.load(ROOT/"saidas/c3/atributos.npz") as h:
            f=h["fpix"]
        with np.load(OUT/"nativo_0/geometria.npz") as h:
            area=f.sum()/h["fpix"].sum()
        # Só auto do primeiro bin. Sem extrapolar propriedades das demais amostras.
        U=np.zeros((ref.size,len(l)))
        U[::ref.shape[1]]=W*(area*ref[:,0]/(W@j["base"]))[:,None]
        return U@j["delta"],U@j["cov"]@U.T


def transferencia(limpo,pesos):
    """R de potência e resíduo cruzado. Esperanças em C_l já sem shot noise."""
    idx=np.flatnonzero(PAIRS[:,0]==PAIRS[:,1])
    auto=pesos[...,idx]/limpo[...,idx]
    assert np.all(auto>0)
    i,j=PAIRS.T
    R=np.sqrt(auto[...,i]*auto[...,j])
    return R,pesos-R*limpo


def momentos(cal,metodo):
    """cal tem forma (semente,f,banda,par). Retorna média prevista e covariância."""
    raw,x=cal
    mean=x.mean(0)
    if metodo.startswith("peso"):
        base=raw.mean(0)
        R,extra=transferencia(base,mean)
    else:
        base=mean
        R,extra=np.ones_like(mean),np.zeros_like(mean)
    return base,R,extra


def modelo(cal,metodo,nbin,pop=True):
    raw,x=cal
    base,R,extra=momentos(cal,metodo)
    # Passar a transferência para o modelo evita dividir o vetor de dados por R(f).
    pred=(R*base+extra)[:,:,:nbin]
    shape=pred.shape[1:]
    mus=pred.reshape(3,-1)
    n=mus.shape[1]
    g=np.arange(n)//nbin
    mask=.2+.8*(g[:,None]==g[None,:])
    cov=np.stack([np.cov(s.reshape(len(x),-1),rowvar=False)*mask
                  for s in x[:,:,:,:nbin].transpose(1,0,2,3)])
    t,J=janela(pred[0]) if pop else (np.zeros(n),np.zeros((n,n)))
    # Ganho de precisão numérica em matrizes com auto e cruzados de escalas distintas.
    std=np.sqrt(cov[0].diagonal())
    cov=cov/std[None,:,None]/std[None,None,:]
    v,C=marginalizar(np.zeros(n),cov,t/std,J/std[:,None]/std[None,:],escala=1.,sigma=1.)
    return mus/std,C,v,std


def perfil(ys,modelo,grade=GRID):
    mus,covs,v,std=modelo
    x=ys.reshape(len(ys),-1)/std-v
    u=grade[:,None]/25
    h=mus[0]+.5*u*(mus[1]-mus[2])+.5*u**2*(mus[1]+mus[2]-2*mus[0])
    a=np.minimum(abs(u),1)[:,:,None]
    C=(1-a)*covs[0]+a*np.where(u[:,:,None]>=0,covs[1],covs[2])
    I=np.linalg.inv(C)
    s,ld=np.linalg.slogdet(C)
    assert np.all(s>0)
    B=np.einsum("lij,lj->li",I,h)
    den=np.einsum("li,li->l",h,B)
    num=x@B.T
    A=np.clip(num/den,.15,2.6)
    # Diagonal de x C^-1 x^T, par de bandas uma vez só.
    i,j=np.triu_indices(x.shape[1])
    Q=I[:,i,j]*(1.+(i!=j))
    chi=np.empty_like(A)
    for k in range(0,len(x),256):
        sl=slice(k,k+256)
        z=x[sl]
        chi[sl]=(z[:,i]*z[:,j])@Q.T
    chi+=ld+A*(A*den-2*num)
    assert np.isfinite(chi).all()
    return chi,A,den


def resultados(chi,A,den,grade=GRID):
    i=chi.argmin(1)
    j=np.arange(len(i))
    minimo=chi[j,i]
    ok=chi<=minimo[:,None]+1
    il=ok.argmax(1)
    ir=len(grade)-1-ok[:,::-1].argmax(1)
    def refinar(h,lado):
        prox=(h+lado).clip(0,len(grade)-1)
        delta=chi[j,prox]-chi[j,h]
        frac=np.divide(minimo+1-chi[j,h],delta,out=np.zeros(len(h)),where=delta>0)
        return grade[h]+frac*(grade[prox]-grade[h])
    inf=refinar(il,-1)
    sup=refinar(ir,1)
    return dict(fnl=grade[i],A=A[j,i],sigma_A_cond=1/np.sqrt(den[i]),inf=inf,sup=sup,
                largura=(sup-inf)/2,borda=(i==0)|(i==len(grade)-1),
                ilhas=ok[:,0].astype(int)+np.sum(ok[:,1:]&~ok[:,:-1],axis=1),
                minimo=minimo)
