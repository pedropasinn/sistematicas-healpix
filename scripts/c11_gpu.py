"""A100. Modelo livre nativo com espectro harmônico exato e Poisson, sem D."""
import os
from pathlib import Path
import time
import json
import hashlib
import argparse
import csv
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'saidas/c11'
cache=OUT/'cache'
cache.mkdir(exist_ok=True,parents=True)
for k in ('TMPDIR','XDG_CACHE_HOME','CUDA_CACHE_PATH','MPLCONFIGDIR'):
    os.environ[k]=str(cache)
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import jax
from jax import random as jr
import jax.numpy as j
from jax.scipy import special
from c11_sht import preparar,sintese,frequencia
from c11_harmonico import dados,FAM
from c11_orbita import atualizar
from c11_diagnostico import gravar,resumir
jax.config.update('jax_enable_x64',True)
COLS=['A','p','a','aceita_campo','aceita_orbita','erro_H','pot_baixa','pot_alta']+[f'beta{k}' for k in range(16)]


def criar(bloco,L,prior):
    @jax.jit
    def executar(state,fix,n,h0,mu,sd,estabilizar):
        sht,freq,X,B,pr,star,e,g,v=fix
        synth=lambda x:sintese(x,sht)
        def energia(u,d,a,p):
            s=j.sqrt(a)
            z=s*(synth(u)+X@d)-g*p
            b=B@d-star*(p/s)
            gal=j.exp(z-a*v)
            t=gal+p*g
            r=s*gal*(e-n/t)
            E=.5*(j.sum(u*u,(0,1,2))+(b*b*pr).sum(0))+(e*t-n*j.log(t)).sum(0)
            gu=u+jax.linear_transpose(synth,u)(r)[0]
            return E,gu,X.T@r+B.T@(pr*b),z
        def kinetic(w,r):
            return .5*(j.sum(w*w,(0,1,2))+(r*r).sum(0))
        def passo(carry,_):
            u,d,a,p,key=carry
            key,kw,kr,ku,kq=jr.split(key,5)
            un=jr.uniform(ku,(5,len(p)),minval=1.e-15,maxval=1.)
            h=h0*(.89+.22*un[0])
            w=jr.normal(kw,u.shape)
            r=jr.normal(kr,d.shape)
            E,gu,gd,z=energia(u,d,a,p)
            E=E+kinetic(w,r)
            lam=.1931833275037836
            def step(_,state):
                y,b,w,r,_,gu,gd,_=state
                for kick in (lam,1-2*lam):
                    w,r=w-h*kick*freq*gu,r-h*kick*gd
                    y,b=y+h*.5*freq*w,b+h*.5*r
                    Ep,gu,gd,zz=energia(y,b,a,p)
                return y,b,w-lam*h*freq*gu,r-lam*h*gd,Ep,gu,gd,zz
            y,b,w,r,Ep,_,_,zz=jax.lax.fori_loop(0,L,step,(u,d,w,r,E,gu,gd,z))
            ratio=E-Ep-kinetic(w,r)
            ok=j.log(un[1])<ratio
            u,d,z=j.where(ok,y,u),j.where(ok,b,d),j.where(ok,zz,z)
            pg=j.sqrt(a)*((star*pr).T@(B@d-star*p/j.sqrt(a)))[0]
            gg=(pr*star**2).sum()
            _,aa,pp,ac=atualizar(z,a,p,e,g,v,n,pg,gg,mu,sd,prior,un[2:5],jr.normal(kq,p.shape),j,special)
            a,p=j.where(estabilizar,a,aa),j.where(estabilizar,p,pp)
            beta=j.sqrt(a)*(B@d)-star*p
            A=j.expm1(2*v[0]*a)/j.expm1(2*v[0])
            modes=(u*u*(freq>0)).sum((0,2))
            cut=len(modes)//2
            low=modes[:cut].sum(0)/cut**2
            high=modes[cut:].sum(0)/(len(modes)**2-cut**2)
            tr=j.concatenate([j.stack([A,p,a,ok,ac&~estabilizar,ratio,low,high]),beta]).T
            return (u,d,a,p,key),tr
        return jax.lax.scan(passo,state,None,length=bloco)
    return executar


def salvar(path,**d):
    tmp=path.with_suffix('.parcial.npz')
    np.savez(tmp,**d)
    tmp.replace(path)


def executar(args):
    path=args.entrada/'nativo.npz'
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as f:
        ns=len(f['cl'])//3
        assert ns==256 or args.cpu
        base=dados(f)
        cl=f['cl']
        freq=frequencia(cl,base[4],ns)
        np.testing.assert_allclose(base[-1]*2,(cl@(2*np.arange(len(cl))+1))/(4*np.pi))
        fix=(preparar(f),freq,*jax.device_put(base))
        cont=f['n']
    seed=args.seed
    prior=args.prior
    cal={}
    if prior=='calibrado':
        with open(args.entrada/'prior.csv') as fp:
            cal={(r['familia'],int(r['i'])):(float(r['mu']),float(r['sd'])) for r in csv.DictReader(fp)}
    kernel=criar(args.bloco,args.L,prior)
    pasta=args.saida/f'ns{ns}'/'livre'/prior
    pasta.mkdir(exist_ok=True,parents=True)
    resumo=[]
    for i in range(args.inicio,min(args.fim,cont.shape[1])):
        for fam in args.familias:
            mu,sd=cal[(fam,i)] if cal else (0.,.01)
            K=args.cadeias
            cfg=json.dumps(dict(ns=ns,fam=fam,i=i,sha=sha,prior=prior,mu=mu,sd=sd,modelo='livre',
                passo=args.passo,L=args.L,seed=seed,cadeias=K,aquecimento=args.aquecimento,
                retidos=args.retidos,bloco=args.bloco,metodo='harmonico',versao=11))
            path=pasta/f'{fam}_{i:02d}.npz'
            ck=path.with_suffix('.estado.npz')
            if not path.exists():
                n=jax.device_put(cont[:,i,FAM.index(fam),None].astype(float))
                if ck.exists():
                    with np.load(ck) as f:
                        assert str(f['config'])==cfg,ck
                        hist=list(f['hist'])
                        tempos=list(f['tempos'])
                        state=tuple(jax.device_put(f[k]) for k in ('u','d','a','p','key'))
                else:
                    key=jr.PRNGKey(np.random.SeedSequence([seed,ns,i,FAM.index(fam)]).generate_state(1)[0])
                    key,ku=jr.split(key)
                    a=j.linspace(.94,1.06,K)
                    p=j.linspace(0.,.045,K) if prior=='misto' else j.clip(mu+sd*j.linspace(-2.,2.,K),0,.14)
                    u=jr.normal(ku,(*freq.shape[:3],K))*(freq>0)
                    state=(u,j.zeros((len(base[1]),K)),a,p,key)
                    hist,tempos=[],[]
                total=(args.aquecimento+args.retidos)//args.bloco
                for k in range(len(hist),total):
                    ini=time.monotonic()
                    state,t=kernel(state,fix,n,args.passo*(.60 if k==0 else 1.),mu,sd,
                                   j.asarray(k<max(1,args.aquecimento//args.bloco//4)))
                    t=np.asarray(t)
                    if not np.isfinite(t).all() or abs(t[:,:,8]).max()>.95:
                        raise ValueError(f'Erro numérico ou intercepto na borda em {path}')
                    hist.append(t)
                    tempos.append(time.monotonic()-ini)
                    print(fam,i,k+1,total,round(tempos[-1],2),'s A p a HMC orb',t[:,:,:5].mean((0,1)).round(6),flush=True)
                    if (k+1)%args.checkpoint==0 and k+1<total:
                        salvar(ck,config=cfg,hist=hist,tempos=tempos,**dict(zip(('u','d','a','p','key'),state)))
                salvar(path,config=cfg,tempos=tempos,tr=np.concatenate(hist)[args.aquecimento:],colunas=COLS)
                ck.unlink(missing_ok=True)
            with np.load(path) as f:
                assert str(f['config'])==cfg
                row=resumir(f)
                resumo.append(row)
                print('R-hat, ESS de A e p',*[row[q] for q in ('rh_A','bulk_A','rh_p','bulk_p')],flush=True)
            gravar(pasta/f'resumo_{args.inicio}_{args.fim}.csv',resumo)


if __name__=='__main__':
    par=argparse.ArgumentParser(description=__doc__)
    par.add_argument('--cpu',action='store_true')
    par.add_argument('--entrada',type=Path,default=OUT/'entrada')
    par.add_argument('--saida',type=Path,default=OUT/'a100')
    par.add_argument('--prior',choices=['misto','calibrado'],default='misto')
    par.add_argument('--familias',nargs='+',choices=FAM,default=FAM)
    for k,val in dict(inicio=0,fim=4,seed=1101,cadeias=4,aquecimento=400,retidos=2000,
                      bloco=50,checkpoint=4,passo=.50,L=3).items():
        par.add_argument('--'+k,default=val,type=type(val))
    args=par.parse_args()
    if min(args.bloco,args.cadeias,args.checkpoint,args.L)<1 or args.inicio<0 or args.passo<=0 or args.retidos<8 or any(
            x<args.bloco or x%args.bloco for x in (args.aquecimento,args.retidos)):
        par.error('Verifique as dimensões e os múltiplos de bloco')
    if args.cpu:
        jax.config.update('jax_platforms','cpu')
    if not args.cpu and jax.default_backend()!='gpu':
        raise RuntimeError('CUDA ausente. Use --cpu apenas para teste.')
    print(jax.__version__,jax.devices(),flush=True)
    executar(args)
