"""Lotes locais de validação do prior calibrado em HMC."""
from c8_ambiente import ROOT, OUT
import time
import argparse
import numpy as np
import pandas as pd
from src.campo.dados import MOCKS,FAMILIAS
from src.campo.posterior import Modelo
from src.campo.calibrado import cadeia
from src.campo.segundo_momento import gemeo


def rodar(ns,parte,partes):
    fim=50 if ns==64 else 32
    prior=pd.read_csv(OUT/'entrada/prior.csv').set_index(['familia','i'])
    with np.load(ROOT/f'saidas/c4/ns{ns}/dados.npz') as z:
        inv=z['inv']
    with np.load(MOCKS/'geometria.npz') as z:
        fp=z['fpix']
    ini=time.monotonic()
    for modelo in ('livre','restrito'):
        m=Modelo(ns,modelo)
        pasta=OUT/'campo'/f'ns{ns}'/modelo
        pasta.mkdir(exist_ok=True,parents=True)
        for i in range(parte*4,fim,partes*4):
            ids=list(range(i,min(i+4,fim)))
            fams=['aditiva','limpo','nao_linear'] if modelo=='livre' else []
            if i<8:
                fams.append('gemeo')
            for fam in fams:
                path=pasta/f'{fam}_{i:02d}.npz'
                if path.exists():
                    continue
                if fam=='gemeo':
                    n=np.column_stack([gemeo(m,inv,fp,j) for j in ids])
                else:
                    n=m.n[:,ids,FAMILIAS.index(fam)]
                z=prior.loc[[(fam,j) for j in ids]]
                tr=cadeia(m,n.astype(float),z.mu.values,z.sd.values,[814,ns,i],
                          224 if ns==64 else 160)
                tmp=path.with_suffix('.tmp.npz')
                np.savez(tmp,tr=tr,ids=ids,mu=z.mu.values,sd=z.sd.values)
                tmp.replace(path)
                print(path.name,modelo,round(time.monotonic()-ini,1),tr.mean((0,2))[:5],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--ns',type=int,default=64)
    p.add_argument('--parte',type=int,default=0)
    p.add_argument('--partes',type=int,default=1)
    args=p.parse_args()
    rodar(args.ns,args.parte,args.partes)
