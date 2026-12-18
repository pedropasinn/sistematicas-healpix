"""Prepara os insumos do lote sem fornecer contagens reais ao simulador."""
import shutil
import numpy as np
from scipy.special import roots_legendre
from numpy.polynomial.legendre import legvander
from scripts.c9_teoria import raiz
from src.fnl import B,ROOT
from src.fnl.rodada14 import OUT,C9,P,PACK,geometria,fatores


def teorias():
    # Mesmos espectros de base e resposta de C9. Refazer a inversão em cada novo ponto.
    with np.load(C9/"teoria_0.npz") as u:
        db,c=u["db"],u["c"]
    x,w=roots_legendre(1536)
    L=legvander(x,767)
    H=L*((2*np.arange(768)+1)/(4*np.pi))
    J=2*np.pi*L.T*w
    for f in P["f"]:
        m=1+f*db/B
        alvo=c*m[:,:,None]*m[:,None,:]
        if f in (0,-25,25):
            with np.load(C9/f"teoria_{f}.npz") as v:
                np.testing.assert_allclose(v["c"],alvo,atol=1e-15)
                gc=v["G"]
        else:
            g=(J@np.log1p(H@alvo.reshape(768,-1))).reshape(768,4,4)
            g[:2]=0
            sd=np.sqrt(g.diagonal(axis1=1,axis2=2).clip(0))
            norm=sd[:,:,None]*sd[:,None,:]
            cor=np.divide(g,norm,out=np.zeros_like(g),where=norm>0)
            cor[:,np.arange(4),np.arange(4)]=0
            esc=np.maximum(1.,-np.linalg.eigvalsh(cor)[:,0]+1e-9)
            gc=(cor/esc[:,None,None]+np.eye(4))*norm
        R=raiz(gc)
        np.testing.assert_allclose(R@R.transpose(0,2,1),gc,atol=1e-14)
        rec=(J@np.expm1(H@gc.reshape(768,-1))).reshape(768,4,4)
        den=np.max(alvo[2:],axis=0).diagonal()
        erro=np.abs(rec-alvo)/np.sqrt(den[:,None]*den[None,:])
        print(f,"erro pico",erro[2:64].max(),"zeros",np.argwhere(gc[2:].diagonal(axis1=1,axis2=2)==0)+[2,1])
        yield R/np.sqrt(2.),((2*np.arange(768)+1)/(4*np.pi))@gc.diagonal(axis1=1,axis2=2)


if __name__=="__main__":
    PACK.mkdir(parents=True,exist_ok=True)
    t,g=geometria()
    F=fatores(t)
    L,var=zip(*teorias())
    print("taxas",t["taxa"],"celulas",len(t["reg"]),"rms",np.sqrt((F-1)**2@t["fpix"]/t["fpix"].sum()))
    np.savez(PACK/"insumos.npz",hpix=t["hpix"],fpix=t["fpix"],taxa=t["taxa"],
             j=t["j"],F=F,L=L,var=var)
    shutil.copyfile(ROOT/"src/fnl/plano14.json",PACK/"plano.json")
