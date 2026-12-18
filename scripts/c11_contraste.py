"""Diagnóstico pareado dos quatro céus, com amplitude espectral independente do HMC."""
from pathlib import Path
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parents[1]/'saidas/c11'


def estimar():
    f=np.load(out/'espectros256.npz')
    m=f['mocks']
    ell=np.arange(m.shape[1])
    # Faixas de 40 multipolos. Não usa os quatro primeiros para obter o molde.
    idx=np.arange(20,768,40)
    modes=np.add.reduceat(2*ell+1,idx)
    bands=np.add.reduceat((2*ell+1)*m,idx,axis=1)/modes
    shot=np.add.reduceat((2*ell+1)*f['shot'],idx)/modes
    ref=bands[4:].mean(0)
    w=modes*ref/(ref+shot)**2
    A=bands@w/(ref@w)
    c8=pd.read_csv(out/'ceus.csv')
    d=c8[(c8.prior=='misto')&(c8.fam=='limpo')&(c8.ns==256)].sort_values('i')
    harm=pd.read_csv(out/'piloto.csv').sort_values('arquivo')
    obs=harm.A.to_numpy()
    assert len(obs)==4
    delta=obs-d.A.values
    r=pd.DataFrame(dict(i=d.i.values,C8=d.A.values,harmonico=obs,ep_mc=harm.ep.values,
                        espectral=A[:4],delta=delta))
    r.to_csv(out/'contraste.csv',index=False)
    print(r.to_string(index=False))
    print('Médias',r.mean().to_dict(),'EP pareado',delta.std(ddof=1)/2,'DP espectral',A[4:].std(ddof=1))
    # Frequência de quartetos com média tão baixa quanto a do lote inicial.
    from itertools import combinations
    q=np.array(list(combinations(A[4:],4)))
    print('Quantil empírico espectral',np.mean(q.mean(1)<=A[:4].mean()))


if __name__=='__main__':
    estimar()
