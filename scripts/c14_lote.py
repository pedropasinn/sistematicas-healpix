"""Lote portátil de C14. Divisão por blocos de 24 sementes em cada f_NL."""
import os
import argparse
import json
import time
import multiprocessing as mp
from pathlib import Path

here=Path(__file__).resolve().parent
if here.name=="scripts":
    here=here.parent/"saidas/c14/pacote"
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("MPLCONFIGDIR",str(here/"cache"))
import numpy as np
import healpy as hp


def simular(item):
    k,i=item
    seed=P["inicio"]+P["passo_seed"]*k+i
    path=out/f"{seed}.npz"
    if path.exists():
        return
    def soma(y):
        return np.bincount(j,y)
    def ruido(s):
        rng=np.random.default_rng(s)
        n=hp.Alm.getsize(767)
        u=rng.standard_normal(n)+1j*rng.standard_normal(n)
        u[:768]=np.sqrt(2)*u[:768].real
        return u
    seeds=np.random.SeedSequence(seed).spawn(10)
    a=[ruido(seeds[l]) for l in (0,7,8,9)]
    teste=i>=P["cal"]
    n=np.empty((5 if teste else 1,ncell,4),np.uint16)
    see=np.empty((2,ncell),np.uint16)
    for b in range(4):
        alm=hp.almxfl(a[0],L[k,:,b,0])
        for h in range(1,b+1):
            alm+=hp.almxfl(a[h],L[k,:,b,h])
        lam=fpix*taxa[b]*np.exp(hp.alm2map(alm,256,pol=False)[hpix]-var[k,b]/2)
        mu=soma(lam)
        y=np.random.default_rng([seed,b,902]).poisson(mu)
        assert y.max()<65536 and mu.min()>0
        n[0,:,b]=y
        def injetar(m):
            rng=np.random.default_rng([seed,b,1414,m])
            prob=(soma(lam*menos[m])/mu).clip(0,1)
            z=rng.binomial(y,prob)+rng.poisson(soma(lam*mais[m]))
            assert z.max()<65536
            return z
        if teste:
            for l,m in enumerate((0,1+b,5+b,9+b),1):
                n[l,:,b]=injetar(m)
        if b==0:
            see[0]=injetar(13)
            see[1]=injetar(14)
    tmp=path.with_suffix(f".{os.getpid()}.part.npz")
    np.savez_compressed(tmp,seed=seed,fnl=P["f"][k],n=n,see=see)
    tmp.replace(path)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=2,choices=range(1,5))
    p.add_argument("--partes",type=int,nargs="+",choices=range(12),default=list(range(12)))
    p.add_argument("--saida",type=Path,default=here/"lote")
    p.add_argument("--somente-lote",action="store_true",help="Gera apenas os céus independentes")
    args=p.parse_args()
    P=json.loads((here/"plano.json").read_text())
    out=args.saida
    out.mkdir(exist_ok=True,parents=True)
    with np.load(here/"insumos.npz") as g:
        hpix,fpix,taxa,j,F,L,var=[g[k] for k in ("hpix","fpix","taxa","j","F","L","var")]
    menos=np.minimum(1,F)
    mais=np.maximum(F-1,0)
    ncell=j.max()+1
    t=time.monotonic()
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for part in args.partes:
            fila=[(k,i) for i in range(part*24,(part+1)*24) for k in range(6)
                  if not (out/f"{P['inicio']+k*P['passo_seed']+i}.npz").exists()]
            for n,_ in enumerate(pool.imap_unordered(simular,fila),1):
                if n%24==0 or n==len(fila):
                    print("parte",part,n,len(fila),round(time.monotonic()-t,1),flush=True)
