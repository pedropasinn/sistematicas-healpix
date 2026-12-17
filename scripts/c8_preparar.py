"""Empacota as entradas de C4 para o amostrador portátil de C8."""
from c8_ambiente import ROOT, OUT
import argparse
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from src.campo.dados import MOCKS, base, FAMILIAS
from src.campo.posterior import Modelo
from src.dados import carregar_tabela


def nativo(t, fim):
    """Mesmo fator de Vecchia de C4, em faixas, sem agregação de filhos."""
    import healpy as hp
    with np.load(MOCKS/'geometria.npz') as arq:
        np.testing.assert_array_equal(t['hpix'], arq['hpix'])
        cg = arq['cl_gauss']
    p = np.argsort(hp.ring2nest(256,t['hpix']))
    h = t['hpix'][p]
    xyz = np.column_stack(hp.pix2vec(256,h))
    tree = cKDTree(xyz)
    th = np.linspace(0,np.pi,131073)
    xi = np.polynomial.legendre.legval(np.cos(th),cg*(2*np.arange(len(cg))+1)/(4*np.pi))
    ind, coef = [], []
    N = len(h)
    for a in range(0,N,8192):
        i = np.arange(a,min(a+8192,N))
        j = tree.query(xyz[i],k=41)[1][:,1:]
        j = np.take_along_axis(j,np.argsort(j>=i[:,None],kind='stable')[:,:10],axis=1)
        ok = j<i[:,None]
        z = xyz[np.c_[i,j]]
        c = np.interp(np.arccos(np.clip(z@z.transpose(0,2,1),-1,1)),th,xi)
        c[:,np.arange(11),np.arange(11)] = xi[0]
        cov = c[:,1:,1:]*ok[:,:,None]*ok[:,None,:]+np.eye(10)*(~ok)[:,None,:]
        cross = c[:,1:,0]*ok
        beta = np.linalg.solve(cov,cross[:,:,None])[:,:,0]
        var = xi[0]-(cross*beta).sum(axis=1)
        coef.append(np.c_[np.ones(len(i)), -beta]/np.sqrt(var[:,None]))
        ind.append(np.c_[i,j])
    D = sparse.csr_matrix((np.vstack(coef).ravel(),np.vstack(ind).ravel(),
                           np.arange(N+1)*11),shape=(N,N))
    D.eliminate_zeros()
    x,g = base(t, lambda a:a[p],t['fpix'][p])
    obs = np.empty((N,fim,3),'i4')
    for i in range(fim):
        with np.load(MOCKS/f'mock_{i:04d}.npz') as f:
            for j,k in enumerate(FAMILIAS):
                obs[:,i,j]=f['n_'+k][p]
    e = t['fpix'][p]*t['n'].sum()/t['fpix'].sum()
    return D,x,g,e,np.full(N,xi[0]),obs,t['n'][p],h


def empacotar(ns):
    fim = {64:50,128:32,256:4}[ns]
    t = carregar_tabela(bin=1)
    if ns==256:
        D,x,g,e,v,n,real,h = nativo(t,fim)
    else:
        m = Modelo(ns,'livre')
        D,x,g,e,v,n,h = m.D,m.x,m.g,m.e,m.v,m.n[:,:fim],m.h
        with np.load(ROOT/f'saidas/c4/ns{ns}/dados.npz') as z:
            real = np.bincount(z['inv'],t['n'])
    assert np.allclose(n,n.astype('i2')) and real.sum()==t['n'].sum()
    path = OUT/'entrada'
    path.mkdir(exist_ok=True)
    arq = path/f'ns{ns}.npz'
    tmp = arq.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,data=D.data,indices=D.indices,indptr=D.indptr,x=x,g=g,e=e,v=v,
                        n=n.astype('i2'),real=real.astype('i4'),hpix=h)
    tmp.replace(arq)
    print(ns,len(h),fim,D.nnz,arq.stat().st_size,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ns',nargs='+',type=int,default=[64,128,256])
    for ns in p.parse_args().ns:
        empacotar(ns)
