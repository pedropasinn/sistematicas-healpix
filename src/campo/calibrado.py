"""HMC de C4 com transporte não centrado e observação externa de p."""
import numpy as np
from scipy.special import ndtr, ndtri
from .posterior import atualizar_a, transporte


def mover(m,n,y,a,p,mu,sd,rng):
    # Proposta independente igual ao prior truncado. O quociente cancela
    # a densidade a priori. A mudança de escala inclui ruído simétrico.
    g,v=m.g[:,None],m.v0[:,None]
    u=np.exp(y-v)+p*g
    lo=ndtr(-mu/sd)
    hi=ndtr((.15-mu)/sd)
    cand=mu+sd*ndtri(lo+rng.random(p.shape)*(hi-lo))
    h=rng.normal(0.,.004,size=p.shape)+cand-p
    yy,aa,lr=transporte(m,y,a,p,cand,h)
    t=np.exp(yy-v)+cand*g
    lr+=np.sum(n*np.log(t/u)-m.e[:,None]*(t-u),axis=0)
    ok=(np.log(rng.random(len(p)))<lr)&(aa>.25)&(aa<4.)
    return np.where(ok,yy,y),np.where(ok,aa,a),np.where(ok,cand,p),ok


def cadeia(m,n,mu,sd,seed,retidos,aquecer=48,checkpoint=None):
    import json
    from .hmc import Campo
    rng=np.random.default_rng(seed)
    campo=Campo(m,n)
    a=np.ones(n.shape[1])
    p=mu.copy()
    v=m.v0[:,None]
    y=np.log((n+15)/(m.e[:,None]+15))+v-m.g[:,None]*p
    y+=rng.normal(size=y.shape)/np.sqrt(m.diag[:,None]+m.e[:,None])
    tr=[]
    inicio=-aquecer
    if checkpoint is not None and checkpoint.exists():
        with np.load(checkpoint) as f:
            np.testing.assert_array_equal(f['seed'],seed)
            np.testing.assert_array_equal(f['mu'],mu)
            np.testing.assert_array_equal(f['sd'],sd)
            assert int(f['aquecer'])==aquecer and int(f['retidos'])==retidos
            y,a,p,inicio=f['y'],f['a'],f['p'],int(f['inicio'])
            rng.bit_generator.state=json.loads(str(f['rng']))
            tr=list(f['tr'])
    for i in range(inicio,retidos):
        h=(.31 if i<5-aquecer else {64:.71,128:.58}[m.ns])*rng.uniform(.89,1.11)
        y,ay,rat=campo.passo(y,a,p,rng,h,round(rng.uniform(1.15,2.25)/h))
        y,a,p,ap=mover(m,n,y,a,p,mu,sd,rng)
        a,aa,q=atualizar_a(m,y,a,rng)
        if i>=0:
            beta=m.B[0]@(y+(a-1)*v)
            z=(1-abs(beta))/np.sqrt(a*m.cov_b[0,0])
            tr.append(np.stack([a,p,q,ay,ap,aa,rat,z]))
        if checkpoint is not None and (i+1+aquecer)%48==0:
            tmp=checkpoint.with_suffix('.tmp.npz')
            np.savez(tmp,inicio=i+1,y=y,a=a,p=p,tr=tr,seed=seed,mu=mu,sd=sd,
                     aquecer=aquecer,retidos=retidos,rng=json.dumps(rng.bit_generator.state))
            tmp.replace(checkpoint)
            print(checkpoint.name,i+1,flush=True)
    tr=np.asarray(tr)
    if not np.isfinite(tr).all() or tr[:,7].min()<10 or tr[:,3].mean()<.35:
        raise ValueError('Cadeia inválida')
    return tr
