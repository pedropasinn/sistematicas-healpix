"""Mesmo diagnóstico de traço após agregação exata dos pares de filhos."""
from c11_traco import curva,comparar,local,out,root
import numpy as np
import healpy as hp
import pandas as pd


def principal():
    th,xi=curva()
    f=np.load(root/'saidas/c8/entrada/ns256.npz')
    h,e=f['hpix'],f['e']
    nest=hp.ring2nest(256,h)
    xyz=np.column_stack(hp.pix2vec(256,h))
    # Blocos de 16 x 16 pais, com as frações de área originais.
    rows=[]
    for ns in (64,128,256):
        fator=(256//ns)**2
        pai,inv=np.unique(nest//fator,return_inverse=True)
        area=np.bincount(inv,e)
        dirs=np.column_stack([np.bincount(inv,e*t) for t in xyz.T])
        dirs/=np.linalg.norm(dirs,axis=1)[:,None]
        ids,ini,counts=np.unique(pai//256,return_index=True,return_counts=True)
        val=np.flatnonzero(counts>240)
        val=val[np.argsort(dirs[ini[val],2])]
        for j in val[np.linspace(0,len(val)-1,16).astype(int)]:
            sl=slice(ini[j],ini[j]+counts[j])
            obs=np.flatnonzero(nest//(256*fator)==ids[j])
            centers=dirs[sl]
            x=xyz[obs]
            w=e[obs]/area[inv[obs]]
            c=np.empty((len(x),counts[j]))
            pix=inv[obs]-ini[j]
            pos=np.flatnonzero(np.diff(pix,prepend=-1))
            for lo in range(0,len(x),128):
                z=x[lo:lo+128]
                a=np.arccos(np.clip(z@x.T,-1.,1.))
                cross=np.expm1(np.interp(a,th,xi))*w
                c[lo:lo+len(z)]=np.add.reduceat(cross,pos,axis=1)
            truth=np.log1p(np.add.reduceat(c*w[:,None],pos,axis=0))
            D=local(truth,centers,10)
            r=comparar(truth,D,area[sl])
            v=np.average(truth.diagonal(),weights=area[sl])
            r['A']=np.expm1(r['a_1.0']*v)/np.expm1(v)
            rows.append(dict(ns=ns,id=ids[j],v=v,**r))
        df=pd.DataFrame(rows)
        df.to_csv(out/'resolucoes.csv',index=False)
        print(df.groupby('ns').mean().to_string(),flush=True)


if __name__=='__main__':
    principal()
