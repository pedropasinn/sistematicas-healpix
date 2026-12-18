"""Teste pareado de transporte da quadrática, bin 1. Sem GPU, só salva os espectros."""
from c13_ambiente import OUT
import os
import argparse
from multiprocessing import get_context
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
from src.simtreino import entrada as E
from src.transferencia.lote import potencia, FAM
from src import dados, dobras, mocks
from pathlib import Path

DEST = OUT/"quadratica"


def preparar():
    import fitsio
    global t, fatores, x
    t,_ = E.entrada(OUT,256)
    gaia = fitsio.read(dados.ESTRELAS)
    mapa = np.empty(12*64**2)
    mapa[gaia["HPXPIXEL"]] = gaia["STARDENS"]
    local,halo = mocks.mapas_estelares(t["hpix"],256,mapa)
    col = [t["s"][:,t["nomes"].index(k)] for k in ("GALDEPTH_Z","PSFSIZE_Z","EBV")]
    fatores = mocks.contaminacoes(dados.carregar_tabela()["n"],t["fpix"],t["s"],*col,
                                    local,halo,mocks.norte_dr9(t["hpix"]))[0]
    s = t["s"]
    u = (s-s.mean(0))/s.std(0)
    x = np.column_stack([np.ones(len(u)),u,u*u])


def prever(n,f,d):
    # Mesmo espaço que a padronização por treino, pois há constante e termos lineares.
    # Somar estatísticas suficientes por parte. As três famílias compartilham o Gram.
    estat = []
    for j in range(5):
        a = d==j
        u = x[a]
        estat.append((u.T@(u*f[a,None]),u.T@n[a],n[a].sum(0),f[a].sum()))
    p = np.empty(n.shape,float)
    for j in range(5):
        gram,xy,nt,area = [sum(col) for col in zip(*(estat[(j+k)%5] for k in (2,3,4)))]
        b = np.linalg.solve(gram,xy)*area/nt
        p[d==j] = np.maximum(.05,x[d==j]@b)
    return p/(f@p/f.sum())


def simular(i):
    dest = DEST/f"q_{i:05d}.npz"
    if dest.exists():
        with np.load(dest) as a:
            assert int(a["i"])==i and a["y"].shape==(3,12) and np.isfinite(a["y"]).all()
        return i
    h,f = t["hpix"],t["fpix"]
    mock = mocks.simular(h,f,256,E.NBAR,t["cg"],fatores,i)
    n = np.column_stack([mock["n_"+fam] for fam in FAM])
    d = dobras.aleatorias(h,5,i)
    p = prever(n,f,d)
    y = np.stack([potencia(t,a,b) for a,b in zip(n.T,p.T)])
    E.gravar(dest,i=i,x=potencia(t,n[:,0]),y=y,familias=FAM)
    return i


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inicio",type=int,default=210)
    parser.add_argument("--ceus",type=int,default=1280)
    parser.add_argument("--procs",type=int,default=2)
    a = parser.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    preparar()
    with get_context("fork").Pool(a.procs) as pool:
        for j,i in enumerate(pool.imap_unordered(simular,range(a.inicio,a.inicio+a.ceus)),1):
            if j%32==0 or j==a.ceus:
                print(j,"céus concluídos",flush=True)
