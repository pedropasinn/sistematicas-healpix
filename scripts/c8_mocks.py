"""Quatro bins no mesmo céu, gravados nas duas resoluções de validação."""
from c8_ambiente import ROOT, OUT
from src.campo.tomografia import parametros, espectros, gerar
import numpy as np
import pandas as pd
from pathlib import Path
import time


def executar():
    dest=OUT/'multi'
    dest.mkdir(exist_ok=True)
    t,real,rates=parametros()
    print(rates,flush=True)
    arq=dest/'teoria.npz'
    if not arq.exists():
        np.savez(arq,rates=rates,**espectros())
    with np.load(arq) as z:
        L=z['L']
        print('rho100',z['cor'][98],flush=True)
    idx={}
    for ns in (64,128):
        with np.load(ROOT/f'saidas/c4/ns{ns}/dados.npz') as z:
            inv=z['inv']
        idx[ns]=inv
        np.savez(dest/f'real{ns}.npz',real=np.array([np.bincount(inv,r) for r in real]))
    ti=time.monotonic()
    res=[]
    for i in range(50):
        path=dest/f'ceu{i:02d}.npz'
        if not path.exists():
            g,y=gerar(i,t,rates,L)
            d={}
            for ns,inv in idx.items():
                if ns==128 and i>=32:
                    continue
                cont=np.array([[np.bincount(inv,r) for r in yk.T] for yk in y])
                np.testing.assert_array_equal(cont.sum(2),y.sum(1))
                assert cont.max()<32767
                d[f'n{ns}']=cont.astype('i2')
                gal=np.array([np.bincount(inv,t['fpix']*r)/np.bincount(inv,t['fpix']) for r in g])
                d[f'corr{ns}']=np.corrcoef(gal)
            tmp=path.with_suffix('.parcial.npz')
            np.savez(tmp,**d)
            tmp.replace(path)
        with np.load(path) as f:
            for ns in idx:
                if f'corr{ns}' in f:
                    c=f[f'corr{ns}']
                    res.append(dict(ns=ns,i=i,**{f'r{a+1}{b+1}':c[a,b] for a,b in zip(*np.triu_indices(4,1))}))
        print(i,round(time.monotonic()-ti,1),flush=True)
    tab=pd.DataFrame(res)
    tab.to_csv(OUT/'correlacoes.csv',index=False)
    print(tab.groupby('ns').mean())

if __name__=='__main__':
    executar()
