"""Amostrador para comparar o núcleo C8 e o transporte condicional C11 em 64 e 128."""
import os
import sys
from pathlib import Path
import argparse
import json
import time
import hashlib

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'saidas/c11'
CACHE = BASE/'cache'
CACHE.mkdir(parents=True,exist_ok=True)
for k in ('TMPDIR','XDG_CACHE_HOME','CUDA_CACHE_PATH'):
    os.environ[k] = str(CACHE)
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from scipy import sparse
from scipy.linalg import cholesky, solve_triangular, cho_solve
import jax
import jax.numpy as j
from jax import random as jr
from jax.scipy import special
from c11_orbita import atualizar
sys.path.insert(0,str(ROOT))
jax.config.update('jax_enable_x64', True)
FAMS = ('aditiva','limpo','nao_linear')
ORDEM = ('limpo','nao_linear','aditiva')
COLS = ['A','p','a','aceita_campo','aceita_p','salto','escala','aceita_a','erro_H','z_borda']


def matriz(d):
    d = d.tocsr()
    tam = np.diff(d.indptr)
    ind = np.zeros((d.shape[0],tam.max()),'i4')
    val = np.zeros(ind.shape)
    i = np.repeat(np.arange(len(tam)),tam)
    k = np.arange(len(i))-d.indptr[i]
    ind[i,k],val[i,k]=d.indices,d.data
    return ind,val


def preparar(f, modelo="livre",ffi=False):
    g = f['g']
    x = np.c_[np.ones(len(g)), f['x']]
    prec = np.r_[0.,1./np.r_[np.full(11,.12),.08,.08,.05]**2]
    if modelo=='livre':
        x = np.c_[x,g-1]
        prec = np.r_[prec,.08**-2]
    elif modelo=='referencia':
        x,prec=x[:,:1],prec[:1]
    D = sparse.csr_matrix((f['data'],f['indices'],f['indptr']),shape=(len(g),)*2)
    z = D@x
    ch = cholesky(z.T@z+np.diag(prec),lower=True)
    L = solve_triangular(ch,(D.T@z).T,lower=True).T
    b0 = cho_solve((ch,True),np.eye(len(prec)))[0]
    v = f['v']/2
    e = f['e']
    def P(u):
        return D.T@(D@u)-L@(L.T@u)
    if ffi:
        from src.campo.hmc import biblioteca
        assert biblioteca.exists()
        d,dt=(D.data,D.indices.astype('i4'),D.indptr.astype('i4')),None
    else:
        d,dt=matriz(D),matriz(D.T)
    return (d,dt,L,e[:,None],g[:,None],v[:,None],
            P(g),g@P(g),v@P(v),D.T@(z@b0),b0[0],2*np.average(v,weights=e),
            np.asarray(D.power(2).sum(0)).T)


def produto(d,u):
    i,w = d
    return j.sum(w[:,:,None]*u[i],axis=1)


def Q(d,dt,z):
    if dt is None:
        return jax.ffi.ffi_call('produto_c4',jax.ShapeDtypeStruct(z.shape,z.dtype))(*d,z)
    return produto(dt,produto(d,z))


def energia(y,a,p,n,fix):
    d,dt,L,e,g,v = fix[:6]
    z = y+(a-1)*v
    q = (Q(d,dt,z)-L@(L.T@z))/a
    gal = j.exp(y-v)
    t = gal+p*g
    return (.5*z*q+e*t-n*j.log(t)).sum(0), q+gal*(e-n/t)


def criar(bloco,modelo,prior,passos,metodo):
    """Um único scan compilado no acelerador. Trajetórias independentes por coluna."""
    @jax.jit
    def executar(estado,fix,n,h0,mu,sd,estabilizar=False):
        d,dt,L,e,g,v,pg,gg,r,b0,s0,vref,diag=fix
        alpha = (len(e)-1)/2
        massa = jax.lax.rsqrt(diag+.5*(n+e))
        def passo(carry,_):
            y,a,p,key = carry
            key,kv,ku,kn,kg = jr.split(key,5)
            un = jr.uniform(ku,(10,len(a)),minval=1.e-15,maxval=1.)
            ga = jr.normal(kn,(2,len(a)))
            h = h0*(.89+.22*un[0])*massa
            vel = jr.normal(kv,y.shape)
            u,grad = energia(y,a,p,n,fix)
            lam = .1931833275037836
            def integrar(i,est):
                t,w,_,gr=est
                w=w-lam*h*gr
                t=t+.5*h*w
                w=w-(1-2*lam)*h*energia(t,a,p,n,fix)[1]
                t=t+.5*h*w
                u1,gr=energia(t,a,p,n,fix)
                return t,w-lam*h*gr,u1,gr
            yp,w,u1,_ = jax.lax.fori_loop(0,passos,integrar,(y,vel,u,grad))
            ratio = u-u1+.5*j.sum(vel**2-w**2,axis=0)
            ay = j.log(un[1])<ratio
            y = j.where(ay,yp,y)
            inicial=(y,a,p)
            t = j.exp(y-v)+g*p
            # Escala global e translação. O jacobiano de (y,a) vale exp((N+2)h).
            def mover(y,a,p,t,pp,h,logq,u):
                scale=j.exp(h)
                aa=a*scale**2
                z=y+(a-1)*v
                c=p-pp/scale
                yy=scale*(z+g*c)-(aa-1)*v
                tt=j.exp(yy-v)+g*pp
                lr=h-c*(pg@z+.5*c*gg)/a+logq
                lr+=j.sum(n*j.log(tt/t)-e*(tt-t),axis=0)
                if prior=='calibrado':
                    lr+=.5*((p-mu)**2-(pp-mu)**2)/sd**2
                ok=(j.log(u)<lr)&(aa>.25)&(aa<4)&(pp>=0)&(pp<.15)
                return (j.where(ok,yy,y),j.where(ok,aa,a),j.where(ok,pp,p),
                        j.where(ok,tt,t),ok&((pp!=p)|(h!=0)))
            if metodo=='orbita' and modelo!='referencia':
                z=y+(a-1)*v
                zz,a,p,ae=atualizar(z,a,p,e,g,v,n,pg@z,gg,mu,sd,prior,un[2:5],ga[0],j,special)
                y=zz-(a-1)*v
                ap=aj=ae&(p!=inicial[2])
            else:
                y,a,p,t,ae=mover(y,a,p,t,p,.005*ga[0],0.,un[2])
                ap=aj=j.zeros_like(ay)
                if modelo!='referencia':
                    # Passeio simétrico refletido em zero, só dentro da parte contínua.
                    escala=j.minimum(.006,1.6*sd)
                    pp=j.abs(p+escala*ga[1])
                    if prior=='misto':
                        pp=j.where(p==0,0.,pp)
                    y,a,p,t,ap=mover(y,a,p,t,pp,j.zeros_like(p),0.,un[3])
                    if prior=='calibrado':
                        # Proposta simétrica ao longo da degenerescência.
                        pp=j.abs(p+sd*2*jr.normal(jr.fold_in(kn,21),p.shape))
                        logq=0.
                    else:
                        norm=-j.expm1(-3.)
                        pp=-.05*j.log1p(-norm*un[4])
                        if prior=='misto':
                            pp=j.where(un[5]<.15,0.,pp)
                            def cor(x):
                                return j.where(x==0,j.log(.5/.15),
                                    x/.05+j.log(.05*norm*.5/(.85*.15)))
                            logq=cor(pp)-cor(p)
                        else:
                            logq=(pp-p)/.05
                    y,a,p,t,aj=mover(y,a,p,t,pp,pp-p,logq,un[6])
            k=y-v
            q=j.sum(k*Q(d,dt,k),0)-j.sum((L.T@k)**2,0)
            aa=.5*(q-r)/jr.gamma(kg,alpha,shape=a.shape)
            ac=(j.log(un[7])<-.5*r*(aa+1/aa-a-1/a))&(aa>.25)&(aa<4)
            a=j.where(ac,aa,a)
            y,a,p=(j.where(estabilizar,b,c) for b,c in zip(inicial,(y,a,p)))
            borda=(1-j.abs(b0@(y+(a-1)*v)))/j.sqrt(a*s0)
            tr=j.stack([j.expm1(vref*a)/j.expm1(vref),p,a,ay,ap,aj,ae,ac,ratio,borda],axis=1)
            return (y,a,p,key),tr
        return jax.lax.scan(passo,estado,None,length=bloco)
    return executar


def salvar(path,**dados):
    tmp=path.with_suffix('.parcial.npz')
    np.savez(tmp,**dados)
    tmp.replace(path)


def executar(args,ns):
    arq=args.entrada/f'ns{ns}.npz'
    sha=hashlib.sha256(arq.read_bytes()).hexdigest()
    with np.load(arq) as f:
        fix=jax.device_put(preparar(f,args.modelo,args.cpu))
        cont=f['n']
        real=f['real']
    passo=args.passo or {64:.71,128:.58,256:.25}[ns]
    kernel=criar(args.bloco,args.modelo,args.prior,round((1.5 if ns==256 else 1.8)/passo),args.metodo)
    nmax=cont.shape[1]
    cal={}
    if args.prior=='calibrado':
        import csv
        with open(args.entrada/'prior.csv') as f:
            cal={(r['familia'],int(r['i'])):(float(r['mu']),float(r['sd'])) for r in csv.DictReader(f)}
    for fam in args.familias:
        fim=1 if fam=='real' else min(nmax,args.fim or nmax)
        for i in range(args.inicio,fim):
            path=args.saida/args.metodo/f'ns{ns}'/args.modelo/args.prior/f'{fam}_{i:02d}.npz'
            path.parent.mkdir(exist_ok=True,parents=True)
            ck=path.with_suffix('.estado.npz')
            mu,sd=cal[(fam,i)] if cal else (0.,.01)
            if sd<=0 or not np.isfinite(mu+sd):
                raise ValueError('Prior inválido')
            cfg=json.dumps(dict(ns=ns,fam=fam,i=i,sha=sha,prior=args.prior,mu=mu,sd=sd,
                modelo=args.modelo,passo=passo,seed=args.seed,cadeias=args.cadeias,
                aquecimento=args.aquecimento,retidos=args.retidos,bloco=args.bloco,versao=11,metodo=args.metodo))
            if path.exists():
                with np.load(path) as res:
                    assert str(res['config'])==cfg and res['tr'].shape==(args.retidos,args.cadeias,len(COLS)),path
                continue
            n=jax.device_put(np.broadcast_to((real if fam=='real' else cont[:,i,ORDEM.index(fam)])[:,None],
                                     (len(real),args.cadeias)).astype(float))
            if ck.exists():
                with np.load(ck) as f:
                    assert str(f['config'])==cfg,ck
                    hist=list(f['hist'])
                    tempos=list(f['tempos'])
                    estado=tuple(jax.device_put(f[k]) for k in ('y','a','p','key'))
            else:
                key=jr.PRNGKey(np.random.SeedSequence([args.seed,ns,i,(*ORDEM,'real').index(fam)]).generate_state(1)[0])
                key,ky=jr.split(key)
                a=j.linspace(.94,1.06,args.cadeias)
                p=j.linspace(0.,.045,args.cadeias)
                if args.prior=='calibrado':
                    p=j.clip(mu+j.linspace(-2.,2.,args.cadeias)*sd,0.,.14)
                if args.modelo=='referencia':
                    p=j.zeros_like(a)
                e,g,v=fix[3:6]
                y=j.log((n+15)/(e+15))+v-g*p+jr.normal(ky,n.shape)/j.sqrt(fix[-1]+e)
                estado=(y,a,p,key)
                hist=[]
                tempos=[]
            total=(args.retidos+args.aquecimento)//args.bloco
            for k in range(len(hist),total):
                inicio=time.monotonic()
                estado,tr=kernel(estado,fix,n,passo*(.60 if k==0 else 1.),mu,sd,k<max(1,args.aquecimento//args.bloco//4))
                tr=np.asarray(tr)
                if not np.isfinite(tr).all() or tr[:,:,9].min()<10:
                    raise ValueError(f'Trajetória inválida ou intercepto na borda em {path}')
                tempos.append(time.monotonic()-inicio)
                hist.append(tr)
                print(ns,fam,i,k+1,total,'s',round(time.monotonic()-inicio,3),
                      'A p a HMC',tr[:,:,:4].mean((0,1)).round(6),flush=True)
                if (k+1)%args.checkpoint==0 and k+1<total:
                    salvar(ck,config=cfg,tempos=tempos,hist=np.array(hist),**dict(zip(('y','a','p','key'),estado)))
            t=np.concatenate(hist)[args.aquecimento:]
            salvar(path,config=cfg,tempos=tempos,tr=t,colunas=COLS)
            if ck.exists():
                ck.unlink()


if __name__=='__main__':
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--entrada',type=Path,default=ROOT/'saidas/c8/entrada')
    pa.add_argument('--saida',type=Path,default=BASE/'gpu')
    pa.add_argument('--ns',type=int,choices=[64,128],nargs='+',default=[64,128])
    pa.add_argument('--familias',nargs='+',choices=(*FAMS,'real'),default=["aditiva"])
    pa.add_argument('--modelo',choices=['livre','restrito','referencia'],default='livre')
    pa.add_argument('--prior',choices=['misto','continuo','calibrado'],default='misto')
    for nome,valor in dict(inicio=0,fim=0,seed=841,cadeias=4,aquecimento=400,retidos=2000,
                            bloco=100,checkpoint=4).items():
        pa.add_argument('--'+nome,type=int,default=valor)
    pa.add_argument('--metodo',choices=['c8','orbita'],default='orbita')
    pa.add_argument('--cpu',action='store_true')
    pa.add_argument('--passo',type=float)
    args=pa.parse_args()
    if min(args.bloco,args.cadeias,args.retidos,args.checkpoint)<1 or args.inicio<0 or args.aquecimento<args.bloco or any(
            n%args.bloco for n in (args.aquecimento,args.retidos)):
        pa.error('Aquecimento e retidos devem ser múltiplos positivos do bloco')
    if args.cpu:
        assert args.cadeias in (1,2,3,4,5,8,10,16)
        jax.config.update('jax_platforms','cpu')
    if not args.cpu and jax.default_backend()!='gpu':
        raise RuntimeError('CUDA não disponível. Use --cpu apenas em pilotos.')
    print(jax.__version__,jax.devices(),flush=True)
    args.saida.mkdir(exist_ok=True,parents=True)
    for ns in args.ns:
        executar(args,ns)
