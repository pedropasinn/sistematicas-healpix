"""Gera reserva e controles limpos. Retomada por semente no Linux ou Colab."""
from pathlib import Path
import argparse
import os
import sys
import time
import multiprocessing as mp

RAIZ=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RAIZ))
cache=RAIZ/"saidas/c12/cache"
cache.mkdir(exist_ok=True,parents=True)
for k in ("MPLCONFIGDIR","TMPDIR","XDG_CACHE_HOME"):
    os.environ[k]=str(cache)
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
sys.dont_write_bytecode=True
import numpy as np
from src.fnl.rodada12 import C9, NOVOS, OUT, arquivo
from src.fnl.ceus import campos, preparar, geometrias, teoria


def simular(i):
    arq=arquivo(i)
    if arq.exists():
        return
    n=np.empty((n64,4),dtype=np.uint16)
    taxa=np.empty_like(n,dtype=np.float32)
    for b,d in enumerate(campos(t,i,g,False)):
        mu=np.bincount(j,t["fpix"]*t["taxa"][b]*(1+d))
        y=np.random.default_rng([i,b,902]).poisson(mu)
        assert y.max()<65536 and mu.min()>0
        n[:,b],taxa[:,b]=y,mu
    tmp=arq.with_suffix(".part.npz")
    np.savez(tmp,n=n,taxa=taxa,seed=i)
    tmp.replace(arq)


if __name__=="__main__":
    (OUT/"plano.json").write_bytes((RAIZ/"src/fnl/plano12.json").read_bytes())
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,choices=range(1,5),default=3)
    p.add_argument("--somente-lote",action="store_true",help="Apenas mocks limpos")
    args=p.parse_args()
    (OUT/"limpos").mkdir(exist_ok=True)
    t=preparar()
    geo=geometrias(t)
    j=geo[64]["inv"]
    n64=len(geo[64]["hpix"])
    g=teoria(0)
    with np.load(C9/"nativo_0/mock_29000.npz") as arq:
        np.testing.assert_allclose(next(campos(t,29000,g,False)),arq["delta"],rtol=1.e-6,atol=1.e-7)
    ids=[i for i in NOVOS if not arquivo(i).exists()]
    start=time.monotonic()
    print("Faltam",len(ids),flush=True)
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for num,_ in enumerate(pool.imap_unordered(simular,ids),1):
            if num%40==0 or num==len(ids):
                print(num,len(ids),round(time.monotonic()-start,2),flush=True)
    for i in NOVOS:
        with np.load(arquivo(i)) as a:
            assert a["seed"]==i and a["n"].shape==a["taxa"].shape==(n64,4)
    print("Completos",len(NOVOS),flush=True)
