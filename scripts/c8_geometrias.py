"""Operadores por bin para o HMC nos dados e projeção de referência."""
from c8_ambiente import OUT,ROOT
from src.campo.dados import geometria,vizinhos
import numpy as np
from scipy import sparse


def preparar(ns):
    with np.load(OUT/'multi/teoria.npz') as f:
        cg=f['cg']
        rates=f['rates']
    with np.load(OUT/f'multi/real{ns}.npz') as f:
        n=f['real']
    with np.load(OUT/f'multi/v{ns}.npz') as f:
        var=f['v']
    geo=None
    for k in range(4):
        path=OUT/'operadores'/f'bin{k+1}'/f'ns{ns}'
        path.mkdir(exist_ok=True,parents=True)
        if (path/'dados.npz').exists():
            continue
        with np.load(ROOT/f'saidas/c4/ns{ns}/dados.npz') as f:
            d={key:f[key] for key in ('e','x','h','g','inv','v')}
        d['e']*=rates[k]/rates[0]
        d['n']=n[k]
        if k==0:
            D=sparse.load_npz(ROOT/f'saidas/c4/ns{ns}/D.npz')
        else:
            if geo is None:
                geo=geometria(ns)
                np.testing.assert_array_equal(geo['h'],d['h'])
            geo['cg']=cg[k]
            D,d['v']=vizinhos(geo,10)
        np.testing.assert_allclose(np.expm1(d['v']),var[k],rtol=1.e-5)
        sparse.save_npz(path/'D.npz',D)
        np.savez(path/'dados.npz',**d)
        print(ns,k+1,D.nnz,d['e'].sum(),flush=True)


if __name__=='__main__':
    for ns in (64,128):
        preparar(ns)
