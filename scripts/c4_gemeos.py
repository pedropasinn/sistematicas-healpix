"""Compara uma tendência estelar aditiva com uma cópia multiplicativa."""
from c4_rodar import OUT
from src.campo.posterior import Modelo
from src.campo.segundo_momento import gemeo, momentos
from src.campo.dados import MOCKS, FAMILIAS
import numpy as np
import pandas as pd


def rodar(ns, fim):
    m = Modelo(ns, 'livre')
    with np.load(OUT/f'ns{ns}'/'dados.npz') as z:
        inv = z['inv']
    with np.load(MOCKS/'geometria.npz') as z:
        fp = z['fpix']
    linhas = []
    for i in range(fim):
        for k, nome in enumerate((*FAMILIAS, 'gemeo')):
            n = gemeo(m, inv, fp, i) if nome=='gemeo' else m.n[:,i,k]
            linhas.append(dict(ns=ns,i=i,familia=nome,**momentos(n, m)))
    df = pd.DataFrame(linhas)
    df.to_csv(OUT/f'gemeos{ns}.csv', index=False)
    print(df.groupby('familia')[['p_media','p_var','A_var','escore_zero']].agg(['mean','std']).to_string())
    for col in ('p_media','p_var'):
        t = df.pivot(index='i', columns='familia', values=col)
        dif = t.aditiva-t.gemeo
        print(col, 'diferença aditiva menos gêmeo', dif.mean(), 'EP', dif.sem())


if __name__=='__main__':
    rodar(64, 50)
    rodar(128, 32)
