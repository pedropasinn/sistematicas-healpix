"""Diagnóstico rápido do integrador 256 com operador esparso C4."""
from c8_ambiente import OUT
from src.campo.hmc import Campo
from types import SimpleNamespace
from c8_gpu import preparar
import numpy as np
from scipy import sparse

with np.load(OUT/'entrada/ns256.npz') as f:
    d,dt,L,e,g,v,*out=preparar(f)
    D=sparse.csr_matrix((f['data'],f['indices'],f['indptr']))
    m=SimpleNamespace(g=g.ravel(),v0=v.ravel(),e=e.ravel(),L=L,D=D,diag=out[-1].ravel())
    n=np.repeat(f['n'][:,0,2,None],4,axis=1).astype(float)
rng=np.random.default_rng(531)
campo=Campo(m,n)
p=np.linspace(0,.045,4)
a=np.linspace(.94,1.06,4)
y=np.log((n+15)/(e+15))+v-g*p+rng.normal(size=n.shape)/np.sqrt(m.diag[:,None]+e)
for h,passos,num in [(.22,5,45),(.28,6,22),(.31,6,22),(.35,5,22),(.39,5,22),(.46,4,22)]:
    rat=[]
    for i in range(num):
        yp,ok,ratio=campo.passo(y,a,p,rng,h*rng.uniform(.89,1.11),passos)
        if h==.22:
            y=yp
        rat.extend(ratio)
    print(h,passos,np.quantile(rat,[0,.5,1]),np.exp(np.minimum(0,rat)).mean(),flush=True)
