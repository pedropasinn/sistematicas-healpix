"""Janelas simultâneas CAMB e inversão lognormal multivariada, com C1 como primeira marginal."""
import numpy as np
import camb
from scipy.special import roots_legendre
from scipy.ndimage import gaussian_filter1d
from numpy.polynomial.legendre import legvander
from src import mocks
from src.populacao import NZ
from src.fnl import B,P,F,OUT


def projetar():
    t = np.genfromtxt(NZ,names=True)
    z = (t["zmin"]+t["zmax"])/2
    nz = np.array([gaussian_filter1d(t[f"bin_{j}_combined"],1.) for j in range(1,5)])
    ze = nz@z/nz.sum(1)
    p = camb.CAMBparams()
    p.set_cosmology(**{k:v for k,v in mocks.PLANCK18.items() if k not in ("As","ns")})
    p.InitPower.set_params(As=mocks.PLANCK18["As"],ns=mocks.PLANCK18["ns"])
    p.Want_CMB=False
    p.set_for_lmax(767,lens_potential_accuracy=0,nonlinear=False)
    p.set_matter_power(redshifts=[*ze[::-1],0.],kmax=2.)
    p.SourceWindows=[camb.sources.SplinedSourceWindow(z=z,W=w,bias=b,source_type="counts")
                     for w,b in zip(nz,B)]
    for k in ("redshift","velocity","timedelay","ISW","potential","lensing"):
        setattr(p.SourceTerms,"counts_"+k,False)
    r=camb.get_results(p)
    cls=r.get_source_cls_dict(lmax=767,raw_cl=True)
    c=np.array([[cls[f"W{i}xW{j}"] for j in range(1,5)] for i in range(1,5)]).transpose(2,0,1)
    tr=r.get_matter_transfer_data()
    D=r.get_sigma8()
    db=[]
    for i,(b,zm) in enumerate(zip(B,ze)):
        k=(np.arange(768)+.5)/r.comoving_radial_distance(zm)
        v=tr.transfer_z("delta_tot",3-i)
        tk=np.interp(k,tr.q,v/v[0])
        db.append(3*1.686*(b-P)*p.omegam*(p.H0/299792.458)**2/(k**2*tk*(D[3-i]/D[-1])))
    return c,np.array(db).T,ze


def raiz(c):
    """Fator triangular com primeira realização fixa. Suporta potência gaussiana nula."""
    l=np.zeros_like(c)
    for i in range(4):
        d=c[:,i,i]-np.sum(l[:,i,:i]**2,axis=1)
        l[:,i,i]=np.sqrt(np.maximum(d,0))
        for j in range(i+1,4):
            v=c[:,j,i]-np.sum(l[:,j,:i]*l[:,i,:i],axis=1)
            np.divide(v,l[:,i,i],out=l[:,j,i],where=d>0)
    return l


def main():
    cl,db,ze=projetar()
    print("z,b,p",ze,B,P,flush=True)
    with np.load(OUT/"nativo_0/geometria.npz") as g:
        win=g["janela"]
        ratio=np.ones(768)
        ratio[2:]=np.sqrt(g["cl_camb"][2:]/cl[2:,0,0])
        print("ajuste janela 1",abs(ratio-1).max())
        cl[:,0]*=ratio[:,None]
        cl[:,:,0]*=ratio[:,None]
    cl*=win[:,None,None]**2
    x,w=roots_legendre(1536)
    L=legvander(x,767)
    H=L*((2*np.arange(768)+1)/(4*np.pi))
    J=2*np.pi*L.T*w
    for f in F:
        mult=1+f*db/B
        alvo=cl*mult[:,:,None]*mult[:,None,:]
        g=(J@np.log1p(H@alvo.reshape(768,-1))).reshape(768,4,4)
        g[:2]=0
        with np.load(OUT/f"nativo_{f}/geometria.npz") as ref:
            print(f,"dif db1",abs(f*db[:,0]-ref["delta_b"]).max())
            np.testing.assert_allclose(f*db[2:,0],ref["delta_b"][2:],rtol=2e-4)
            np.testing.assert_allclose(alvo[2:,0,0],ref["cl_pix"][2:],rtol=2e-4)
            g[:,0,0]=ref["cl_gauss"]
        # Autopotências negativas após inversão são truncadas como em C1.
        # Preserva as diagonais e reduz só correlações incompatíveis.
        sd=np.sqrt(g.diagonal(axis1=1,axis2=2).clip(0))
        norm=sd[:,:,None]*sd[:,None,:]
        cor=np.divide(g,norm,out=np.zeros_like(g),where=norm>0)
        cor[:,np.arange(4),np.arange(4)]=1
        cor-=np.eye(4)
        esc=np.maximum(1.,-np.linalg.eigvalsh(cor)[:,0]+1e-9)
        gc=(cor/esc[:,None,None]+np.eye(4))*norm
        R=raiz(gc)
        np.testing.assert_allclose(R@R.transpose(0,2,1),gc,atol=1e-14)
        rec=(J@np.expm1(H@gc.reshape(768,-1))).reshape(768,4,4)
        den=np.max(alvo[2:],axis=0).diagonal()
        erro=np.abs(rec-alvo)/np.sqrt(den[:,None]*den[None,:])
        print(f,"correção",np.where(esc>1)[0],"zerados",np.argwhere(sd[2:]==0)+[2,1],
              "erro pico",erro[2:64].max(),flush=True)
        np.savez(OUT/f"teoria_{f}.npz",c=alvo,G=gc,L=R,rec=rec,db=db,ze=ze,esc=esc)


if __name__=="__main__":
    main()
