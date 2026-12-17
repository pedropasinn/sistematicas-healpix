"""Aplicação cega dos dois modelos ao gêmeo puramente multiplicativo em 64."""
import argparse

from c4_rodar import OUT, amostrar
from c4_replicas import dividido
from src.campo.dados import MOCKS
from src.campo.metricas import integrar
from src.campo.posterior import Modelo
from src.campo.segundo_momento import gemeo
import numpy as np
import pandas as pd


def caminho(modelo, semente, inicio):
    return OUT/'falsificacao'/f'{modelo}_{semente}_{inicio}.npz'


def rodar(modelo, semente):
    (OUT/'falsificacao').mkdir(exist_ok=True)
    m = Modelo(64,modelo)
    with np.load(OUT/'ns64'/'dados.npz') as z:
        inv = z['inv']
    with np.load(MOCKS/'geometria.npz') as z:
        fp = z['fpix']
    for i in (0,4):
        arq = caminho(modelo,semente,i)
        if arq.exists():
            continue
        n = np.column_stack([gemeo(m,inv,fp,j) for j in range(i,i+4)]).astype(float)
        rng = np.random.default_rng([semente,64,i])
        tr, _, _ = amostrar(m,n,rng,48,512,.71,.5,None,global_=True,verbose=True)
        tmp = arq.with_suffix('.parcial.npz')
        np.savez(tmp,tr=tr[48:])
        tmp.replace(arq)


def resumir():
    linhas = []
    ref = pd.read_csv(OUT/'ceus.csv')
    ref = ref[(ref.ns==64) & (ref.modelo=='referencia')].set_index('i')
    for modelo in ('restrito','livre'):
        m = Modelo(64,modelo)
        for i in (0,4):
            dados = []
            for s in (1421,3451):
                with np.load(caminho(modelo,s,i)) as z:
                    dados.append(z['tr'])
            for j in range(4):
                tr = np.concatenate(dados)[:,:,j]
                a,p,q = tr[:,:3].T
                r = integrar(m,q,p)
                linhas.append(dict(modelo=modelo,i=i+j,A=r['A'],cobre=r['cobre'],
                    desloc=r['A']-ref.at[i+j,'A'],
                    p=p.mean(),p_zero=(p==0).mean(),rh_a=dividido(a.reshape(4,-1)),
                    rh_p=dividido(p.reshape(4,-1))))
    df = pd.DataFrame(linhas)
    df.to_csv(OUT/'falsificacao.csv',index=False)
    print(df.to_string(index=False))
    print(df.groupby('modelo').mean().to_string())
    print(df.groupby('modelo')[['desloc','p']].sem())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modelo', choices=('restrito','livre'))
    parser.add_argument('--semente', type=int, choices=(1421,3451), default=1421)
    args = parser.parse_args()
    if args.modelo:
        rodar(args.modelo,args.semente)
    else:
        resumir()
