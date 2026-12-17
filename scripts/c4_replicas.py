"""Compara duas cadeias independentes nos mesmos céus, sem reutilizar os ajustes."""
from c4_rodar import OUT
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.special import ndtri


def tracos(nome, mod, ns):
    out = {}
    for arq in (OUT/nome/f'ns{ns}'/mod).glob('aditiva_??_??.npz'):
        with np.load(arq) as z:
            x = z['tr'][int(z['aquecer']):]
            for j, i in enumerate(z['ids']):
                out[i] = x[:, :2, j]
    return out


def dividido(x):
    """R-hat dividido com postos normalizados, incluindo dispersão dobrada."""
    def rhat(x):
        y = ndtri((rankdata(x)-.375)/(x.size+.25)).reshape(x.shape)
        w = np.mean(y.var(axis=1, ddof=1))
        if w==0:
            return np.nan
        return np.sqrt(1-1/y.shape[1]+np.var(y.mean(axis=1), ddof=1)/w)
    return max(rhat(x),rhat(abs(x-np.median(x))))


def comparar(tag, modelo, ns, replica):
    original, adicional = [tracos(nome, modelo, ns) for nome in (tag,replica)]
    vref = np.load(next((OUT/tag/f'ns{ns}'/modelo).glob('aditiva_??_??.npz')))['vref']
    def amplitude(a):
        return np.expm1(vref*a)/np.expm1(vref)
    linhas = []
    for i, segunda in adicional.items():
        primeira = original[i]
        n = min(len(primeira), len(segunda))//2
        juntas = np.stack([primeira[:2*n],segunda[:2*n]]).reshape(4,n,2)
        linhas.append(dict(ns=ns, modelo=modelo, nome=tag, i=i,
                           rh_A=dividido(juntas[:,:,0]), rh_p=dividido(juntas[:,:,1]),
                           dif_A=amplitude(segunda[:,0]).mean()-amplitude(primeira[:,0]).mean(),
                           dif_p=segunda[:,1].mean()-primeira[:,1].mean()))
    return linhas


if __name__=='__main__':
    ensaios = [('principal','restrito',64,'replica'), ('variancia','livre',64,'replica'),
               ('principal','restrito',128,'replica'), ('sobreposicao','livre',64,'replica_mista'),
               ('transporte1421','livre',64,'transporte3451'),
               ('transporte1421','restrito',128,'transporte3451')]
    linhas = []
    for args in ensaios:
        if (OUT/args[3]/f'ns{args[2]}'/args[1]).is_dir():
            linhas.extend(comparar(*args))
    t = pd.DataFrame(linhas).sort_values(['ns','nome','i'])
    t.to_csv(OUT/'replicas.csv',index=False)
    print(t.to_string(index=False))
    print(t.groupby(['nome','ns']).agg({'dif_A':['mean','std'],'rh_A':['median','max'],
                                       'rh_p':['median','max']}))
