"""Viés de pseudo-verossimilhança gaussiana nos blocos HEALPix, sem simular céu."""
from pathlib import Path
import numpy as np
import healpy as hp
import pandas as pd
from scipy.linalg import solve_triangular,eigh
from scipy.optimize import brentq
from scipy.spatial import cKDTree
root=Path(__file__).resolve().parents[1]
out=root/'saidas/c11'


def curva():
    c=np.load(root/'saidas/mocks/bin1/geometria.npz')['cl_gauss']
    th=np.linspace(0,np.pi,131073)
    xi=np.polynomial.legendre.legval(np.cos(th),c*(2*np.arange(len(c))+1)/(4*np.pi))
    return th,xi


def local(c,xyz,m):
    N=len(c)
    i=np.arange(N)
    prox=cKDTree(xyz).query(xyz,k=4*m+1)[1][:,1:]
    j=np.take_along_axis(prox,np.argsort(prox>=i[:,None],kind='stable')[:,:m],axis=1)
    ok=j<i[:,None]
    cov=c[j[:,:,None],j[:,None,:]]*ok[:,:,None]*ok[:,None,:]+np.eye(m)*(~ok)[:,None,:]
    cross=c[i[:,None],j]*ok
    beta=np.linalg.solve(cov,cross[:,:,None])[:,:,0]
    var=c.diagonal()-(cross*beta).sum(1)
    d=np.eye(N)
    d[i[:,None],j]=-beta
    return d/np.sqrt(var[:,None])


def comparar(c,d,e):
    # A diagonalização usa variáveis multiplicadas por sqrt(exposição).
    s=solve_triangular(d,np.eye(len(c)),lower=True)
    b=np.sqrt(e)[:,None]
    cc=(s@s.T)*b*b.T
    l,u=eigh(cc,driver='evd')
    t=(u*((c*b*b.T)@u)).sum(0)
    r=dict(var=np.trace(cc)/(e@c.diagonal()),erro=np.linalg.norm(d@c@d.T-np.eye(len(c)))/np.sqrt(len(c)))
    for f in (0.,.3,1.,3.,100.):
        def score(a):
            return np.sum(l*(t-a*l)/(f+a*l)**2)
        r['a_'+str(f)]=brentq(score,.1,3.)
    return r


def main():
    th,xi=curva()
    f=np.load(root/'saidas/c8/entrada/ns256.npz')
    h,e=f['hpix'],f['e']
    xyz=np.column_stack(hp.pix2vec(256,h))
    nest=hp.ring2nest(256,h)
    ids,where,n=np.unique(nest//1024,return_index=True,return_counts=True)
    valid=np.flatnonzero(n>940)
    valid=valid[np.argsort(xyz[where[valid],2])]
    rows=[]
    for j in valid[np.linspace(0,len(valid)-1,12).astype(int)]:
        sel=slice(where[j],where[j]+n[j])
        z=xyz[sel]
        c=np.interp(np.arccos(np.clip(z@z.T,-1,1)),th,xi)
        np.fill_diagonal(c,xi[0])
        for m in (5,10,20,40,64):
            r=comparar(c,local(c,z,m),e[sel])
            r['A']=np.expm1(r['a_1.0']*xi[0])/np.expm1(xi[0])
            rows.append(dict(bloco=ids[j],n=len(z),m=m,z=z[:,2].mean(),**r))
        df=pd.DataFrame(rows)
        df.to_csv(out/'traco.csv',index=False)
        print(df.groupby('m').mean().round(5).to_string(),flush=True)


if __name__=='__main__':
    main()
