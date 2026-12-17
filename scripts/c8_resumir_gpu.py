"""Resumo de cadeias C8 finalizadas. Não requer arquivos dos mocks."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata


def rhat(v):
    s=len(v)//2
    z=v[:2*s].reshape(2,s,-1).transpose(0,2,1).reshape(-1,s)
    def escala(x):
        u=ndtri((rankdata(x)-.375)/(x.size+.25)).reshape(x.shape)
        w=u.var(axis=1,ddof=1).mean()
        if w==0:
            return np.inf if np.ptp(x)>0 else np.nan
        return np.sqrt(1-1/s+u.mean(axis=1).var(ddof=1)/w)
    return max(escala(z),escala(abs(z-np.median(z))))


def resumir(path):
    linhas=[]
    for arq in sorted(path.glob('ns*/*/*/*_??.npz')):
        with np.load(arq) as z:
            cfg=json.loads(str(z['config']))
            t=z['tr']
            assert (len(t),t.shape[1])==(cfg['retidos'],cfg['cadeias'])
            assert np.isfinite(t).all()
            A,p=t[:,:,0],t[:,:,1]
            lo,hi=np.quantile(A,[.16,.84])
            linhas.append(dict(**{k:cfg[k] for k in ('ns','fam','modelo','prior','i','retidos','cadeias')},
                A=A.mean(),lo=lo,hi=hi,largura=(hi-lo)/2,cobre=int(lo<=1<=hi),
                p=p.mean(),sd_p=p.std(),prob_zero=(p==0).mean(),rh_A=rhat(A),rh_p=rhat(p),
                aceite=t[:,:,3].mean(),pior_aceite=t[:,:,3].mean(0).min(),max_H=abs(t[:,:,8]).max()))
    if not linhas:
        raise ValueError('Nenhuma cadeia completa')
    with (path/'resumo_gpu.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    print(len(linhas),'céus completos')
    print('R-hat A > 1.01:',sum(x['rh_A']>1.01 for x in linhas))
    print('Pior aceitação:',min(x['pior_aceite'] for x in linhas))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pasta',type=Path)
    resumir(p.parse_args().pasta)
