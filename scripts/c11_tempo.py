"""Mede custo dos dois kernels no mesmo núcleo, em blocos alternados, sem compilação."""
import time
import numpy as np
import csv
from c11_mistura import ROOT,BASE,criar,preparar,jax,jr


def teste(ns,bloco):
    f=np.load(ROOT/f'saidas/c8/entrada/ns{ns}.npz')
    fix=jax.device_put(preparar(f,'livre',True))
    e,g,v=fix[3:6]
    n=jax.device_put(np.broadcast_to(f['n'][:,0,2,None],(len(e),4)).astype(float))
    p=np.linspace(0.,.045,4)
    a=np.linspace(.94,1.06,4)
    key,ky=jr.split(jr.PRNGKey(123))
    y=np.log((n+15)/(e+15))+v-g*p+jr.normal(ky,n.shape)/np.sqrt(fix[-1]+e)
    h={64:.71,128:.58}[ns]
    met=['c8','orbita']
    kernels={k:criar(bloco,'livre','misto',3,k) for k in met}
    estados={k:(y,a,p,key) for k in met}
    with open(BASE/f'tempo{ns}.csv','w') as fp:
        w=csv.writer(fp)
        w.writerow(['ns','metodo','bloco','n','parede','cpu','aceite'])
        for i in range(-2,10):
            for k in met[::(-1)**(i%2)]:
                ini=time.monotonic()
                proc=time.process_time()
                estados[k],t=kernels[k](estados[k],fix,n,h if i>-2 else .6*h,0.,.01,i==-2)
                tr=np.asarray(t)
                assert np.isfinite(tr).all()
                w.writerow([ns,k,i,bloco,time.monotonic()-ini,time.process_time()-proc,tr[:,:,3].mean()])
                fp.flush()


if __name__=='__main__':
    jax.config.update('jax_platforms','cpu')
    teste(64,50)
    jax.clear_caches()
    teste(128,20)
