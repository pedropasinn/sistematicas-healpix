"""Pares reais dentro do pixel nativo. Referência contínua até o corte do gerador."""
from pathlib import Path
import fitsio
import numpy as np
import pandas as pd
import healpy as hp

root=Path(__file__).resolve().parents[1]
out=root/'saidas/c11'
edges=np.array([0,1/60,5/60,.25,.5,1.,2.,4.,8.,12.,60.])


def alvos(h,n):
    idx=np.full(hp.nside2npix(256),-1)
    idx[h]=np.arange(len(h))
    rows=[]
    with fitsio.FITS(root/'dados/lrg_xcorr/catalogs/dr9_lrg_pzbins.fits') as f:
        for i in range(0,f[1].get_nrows(),300000):
            a=f[1][i:i+300000]
            use=(a['pz_bin']==1)&(a['lrg_mask']==0)
            for k in 'GRZ':
                use&=a['PIXEL_NOBS_'+k]>=2
            ra,dec=a['RA'][use],a['DEC'][use]
            ix=idx[hp.ang2pix(256,ra,dec,lonlat=True)]
            rows.append(np.c_[ix,ra,dec][ix>=0])
    x=np.vstack(rows)
    perm=np.argsort(x[:,0])
    np.testing.assert_array_equal(np.bincount(x[:,0].astype(int),minlength=len(n)),n)
    return hp.ang2vec(x[perm,1],x[perm,2],lonlat=True)


def dist(a,b):
    return 2*np.arcsin(.5*np.linalg.norm(a-b,axis=1))


def calcular():
    f=np.load(root/'saidas/c8/entrada/ns256.npz')
    h,n,e=f['hpix'],f['real'],f['e']
    xyz=alvos(h,n)
    geo=np.load(root/'saidas/mocks/bin1/geometria.npz')
    perm=np.argsort(geo['hpix'])
    frac=geo['fpix'][perm[np.searchsorted(geo['hpix'][perm],h)]]
    x=np.c_[np.ones(len(h)),f['x'],f['g']]
    mu=x@(np.linalg.pinv((x.T*e)@x)@(x.T@n))*e
    # Curva sem janela na separação verdadeira. A integração dos pares faz a janela.
    cl=geo['cl_camb']
    ang=np.linspace(0,np.deg2rad(1.),16385)
    xi=np.polynomial.legendre.legval(np.cos(ang),cl*(2*np.arange(len(cl))+1)/(4*np.pi))
    rad=np.deg2rad(edges/60)
    start=np.cumsum(n)-n
    nest=hp.ring2nest(256,h)
    groups=np.array([.2,.90,.97,.99])
    obs=np.zeros((len(groups),len(rad)-1))
    pred=obs.copy()
    rng=np.random.default_rng(1784)
    # Duas posições independentes, uniformes nos descendentes de cada pixel.
    for lo in range(0,len(h),4096):
        sel=np.arange(lo,min(lo+4096,len(h)))
        a,b=np.triu_indices(n[sel].max(),1)
        i,j=np.where(b[None,:]<n[sel,None])
        pix=sel[i]
        d=dist(xyz[start[pix]+a[j]],xyz[start[pix]+b[j]])
        K=64
        offset=rng.integers(1024**2,size=(2,len(sel)*K))
        children=np.repeat(nest[sel]*1024**2,K)+offset
        dr=dist(*[np.column_stack(hp.pix2vec(256*1024,t,nest=True)) for t in children])
        weight=np.repeat(.5*mu[sel]**2/K,K)*(1+np.interp(dr,ang,xi))
        for j,cut in enumerate(groups):
            mask=np.repeat(frac[sel]>cut,K)
            obs[j]+=np.histogram(d[frac[pix]>cut],rad)[0]
            pred[j]+=np.histogram(dr[mask],rad,weights=weight[mask])[0]
    res=[]
    for cut,O,P in zip(groups,obs,pred):
        for l,r,a,b in zip(edges[:-1],edges[1:],O,P):
            res.append(dict(corte=cut,n_pix=(frac>cut).sum(),min_arc=l,max_arc=r,
                     pares=int(a),esperado=b,excesso=a-b,razao=a/b if b>0 else np.nan))
    df=pd.DataFrame(res)
    print(df.to_string(index=False),flush=True)
    df.to_csv(out/'subpixel.csv',index=False)


if __name__=='__main__':
    calcular()
