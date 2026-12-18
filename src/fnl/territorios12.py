"""Operadores de mapa para as duas bandas inferiores da rodada 9."""
import numpy as np
import healpy as hp
from scipy.special import sph_harm_y
from src.fnl.rodada12 import ROOT


def harmonicos(h):
    theta,phi=hp.pix2ang(32,h)
    cols=[]
    for l in range(2,8):
        for m in range(l+1):
            v=sph_harm_y(l,m,theta,phi)
            if m==0:
                cols.append(v.real)
            else:
                cols.extend([np.sqrt(2)*v.real,np.sqrt(2)*v.imag])
    return hp.nside2pixarea(32)*np.column_stack(cols)


def projetar(X,w,Y):
    """Remove do operador os modos de contaminação. Aceita posto incompleto."""
    x=X-np.average(X,weights=w,axis=0)
    x=x/np.maximum(x.std(0),1.e-12)
    x=np.c_[np.ones(len(x)),x]
    b=np.linalg.lstsq(x*np.sqrt(w[:,None]),Y*np.sqrt(w[:,None]),rcond=1.e-9)
    return Y-x@b[0],b[2]-1


def segmentar(t,g):
    r=g[64]
    f=r["fpix"]
    # Maior área em 256 decide a origem de cada pixel de contagem em 64.
    nomes=["norte","decals","des"]
    regioes=np.array(nomes)[np.column_stack([r["media"](t["regiao"]==k) for k in nomes]).argmax(1)]
    ra,dec=hp.pix2ang(64,r["hpix"],lonlat=True)
    _,b=hp.Rotator(coord=['C','G'])(ra,dec,lonlat=True)
    mascaras={"total":np.ones(len(f),bool),**{n:regioes==n for n in nomes},
              "gal_norte":b>0,"gal_sul":b<=0}
    def decil(x):
        j=np.argsort(x)
        return x[j[np.searchsorted(np.cumsum(f[j]),.90*f.sum())]]
    cortes=np.array([decil(v) for v in r["s"][:,:2].T])
    ok=r["s"][:,:2]<=cortes
    return mascaras,ok,cortes


def adicionais(t,g):
    r=g[64]
    novos={}
    m=t["m"]
    with np.load(ROOT/"saidas/c3/atributos.npz") as z:
        x=z["x"]
        for k,v in zip(z["nomes"][16:],x[:,16:].T):
            if k in ("seeing_q10_r","seeing_q10_z"):
                continue
            a=np.zeros(len(m))
            a[m]=v-np.average(v,weights=t["fpix"][m])
            novos[str(k)]=r["media"](a)
    from astropy.io import fits
    from src.dados import ESTRELAS
    a=fits.getdata(ESTRELAS)
    star=np.zeros(hp.nside2npix(64))
    star[a["HPXPIXEL"]]=a["STARDENS"]
    star=hp.ud_grade(star,256)
    novos["halo_1grau"]=r["media"](hp.smoothing(star,sigma=np.deg2rad(1.),iter=0,pol=False)[t["hpix"]])
    for k in ("norte","des"):
        novos["area_"+k]=r["media"](t["regiao"]==k)
    nomes=t["nomes"]+["seeing_q10_r","seeing_q10_z"]
    return nomes+list(novos),np.column_stack([r["s"],*novos.values()])


def operador(g,mask,Y,x,escopo="local",p=18):
    """Mapa de 64 para alms de 32. Mesmo peso de área em dados e simulações."""
    j=g[32]["pai"]
    f=g[64]["fpix"]
    a=np.bincount(j,mask*f)
    ativo=a>0
    u=j[mask]
    def media(X):
        return np.column_stack([np.bincount(u,f[mask]*v[mask],minlength=len(a))[ativo]/a[ativo] for v in X.T])
    X=media(x)
    z=Y[ativo]
    w=a[ativo]
    M=np.zeros((len(f),len(z.T)))
    if escopo=="local":
        Z,posto=projetar(X[:,:p],w,z)
        M[mask]=Z[np.cumsum(ativo)[u]-1]
    elif escopo=="global":
        # Projetar antes do recorte e retirar só o monopolo do recorte.
        M[mask]=(z-np.average(z,weights=w,axis=0))[np.cumsum(ativo)[u]-1]
        medias=np.column_stack([np.bincount(j,f*v) for v in M.T])/np.bincount(j,f)[:,None]
        Z,posto=projetar(g[32]["s"],g[32]["fpix"],medias)
        M+=(Z-medias)[j]
    else:
        raise ValueError(escopo)
    X-=np.average(X,axis=0,weights=w)
    template=(X.T*(w/4.))@z
    sky=(w@w)/16/hp.nside2npix(32)
    return M/4,template,sky,posto
