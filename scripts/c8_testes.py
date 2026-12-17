"""Testes de equivalência e retomada sem GPU."""
from c8_ambiente import OUT
import c8_gpu as gpu
import numpy as np
import jax
from src.campo.posterior import Modelo

def testar():
    m=Modelo(64,'livre')
    with np.load(OUT/'entrada/ns64.npz') as f:
        fix=jax.device_put(gpu.preparar(f))
        np.testing.assert_array_equal(f['n'],m.n)
        np.testing.assert_allclose(fix[2],m.L,atol=1.e-10)
    n=m.n[:,:4,2].astype(float)
    a=np.linspace(.9,1.1,4)
    p=np.linspace(0.,.04,4)
    v=m.v0[:,None]
    y=np.random.default_rng(518).normal(0.,.21,n.shape)
    u,grad=gpu.energia(y,a,p,n,fix)
    z=y+v*(a-1)
    t=np.exp(y-v)+p*m.g[:,None]
    ref=np.sum(.5*z*m.P(z)/a+m.e[:,None]*t-n*np.log(t),axis=0)
    np.testing.assert_allclose(u,ref,rtol=1.e-11)
    np.testing.assert_allclose(grad,m.P(z)/a+np.exp(y-v)*(m.e[:,None]-n/t),atol=1.e-10)
    print('Energia e gradiente iguais a C4',flush=True)
    key=jax.random.PRNGKey(230)
    inicial=(y,a,p,key)
    fn=gpu.criar(2,'livre','misto',2)
    s,tr=fn(inicial,fix,n,.5,0.,.01)
    gpu.salvar(OUT/'cache/estado_teste.npz',**dict(zip('yapk',s)))
    with np.load(OUT/'cache/estado_teste.npz') as f:
        novo=tuple(jax.device_put(f[k]) for k in 'yapk')
    r=fn(s,fix,n,.5,0.,.01)
    rr=fn(novo,fix,n,.5,0.,.01)
    for u,v in zip(jax.tree_util.tree_leaves(r),jax.tree_util.tree_leaves(rr)):
        np.testing.assert_array_equal(u,v)
    print('Retomada idêntica, inclusive gerador aleatório')

if __name__=='__main__':
    testar()
