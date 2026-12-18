"""Teste condicional em a=1, p=0. Colunas com o mesmo céu e inícios distintos."""
import sys
from pathlib import Path
import numpy as np
from scipy import sparse
import argparse
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from src.campo.hmc import Campo
from src.campo.posterior import Modelo

out=root/'saidas/c11'
mock=root/'saidas/mocks/bin1'


def testar(arq,npassos,h,L):
    pasta=out/arq.stem
    pasta.mkdir(exist_ok=True)
    with np.load(arq) as f:
        D=sparse.csr_matrix(tuple(f[k] for k in ('data','indices','indptr')))
        sparse.save_npz(pasta/'D.npz',D)
        np.savez(pasta/'dados.npz',h=f['hpix'],n=f['n'][:,0,0],**{k:f[k] for k in 'gvxe'})
    m=Modelo(256,'livre',pasta)
    geom=np.load(mock/'geometria.npz')
    perm=np.argsort(geom['hpix'])
    perm=perm[np.searchsorted(geom['hpix'][perm],m.h)]
    np.testing.assert_array_equal(geom['hpix'][perm],m.h)
    n=m.n[:,None]*np.ones((1,2))
    def stats(g):
        return [np.mean((D@g)**2,0),np.var(g,0)/m.vref,
                np.mean((np.exp(g-m.vref/2)-1)**2,0)/np.expm1(m.vref)]
    obs=[]
    for i in range(50):
        with np.load(mock/f'mock_{i:04d}.npz') as f:
            g=np.log1p(f['delta'][perm].astype(float))+m.vref/2
            if i==0:
                verdade=g.copy()
                np.testing.assert_array_equal(m.n,f['n_limpo'][perm])
            obs.append(stats(g))
    print('Dg², var/v, segundo momento/previsto',np.mean(obs,0),np.std(obs,0)/7,obs[:1],flush=True)
    np.savetxt(pasta/'verdade.csv',obs,delimiter=',',header='energia,var,contraste')
    rng=np.random.default_rng(883)
    inicial=np.log((m.n+15)/(m.e+15))+m.v0+rng.normal(size=len(m.n))/np.sqrt(m.diag+m.e)
    y=np.c_[verdade,inicial]
    campo=Campo(m,n)
    with open(pasta/'fixo.csv','w') as f:
        print('passo,inicio,energia,var,contraste,aceite,logMH',file=f)
        for k in range(npassos+1):
            if k:
                y,ok,r=campo.passo(y,np.ones(2),np.zeros(2),rng,h*rng.uniform(.89,1.11)*(.6 if k<=15 else 1),L)
            else:
                ok=r=np.zeros(2)
            z=np.array(stats(y))
            for j in (0,1):
                print(k,('verdade','c8')[j],*z[:,j],int(ok[j]),r[j],sep=',',file=f,flush=True)
            if k%25==0: print(k,z,ok,r,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arq',type=Path,default=root/'saidas/c8/entrada/ns256.npz')
    p.add_argument('--n',type=int,default=300)
    p.add_argument('--h',type=float,default=.25)
    p.add_argument('--L',type=int,default=6)
    testar(*vars(p.parse_args()).values())
