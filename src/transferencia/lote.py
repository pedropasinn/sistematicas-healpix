"""Entradas do lote e reconstrução dos escores de potência injetada."""
from collections import Counter
from pathlib import Path
import json

import healpy as hp
import numpy as np

from src import espectro as E, mocks

ROOT = Path(__file__).resolve().parents[2]
B = np.array([2,4,6,8,10,15,20,30,50,80,130,200,300])
FAM = ("limpo","nao_linear","nao_local")
GEO = ("aleatorias","blocos_8")
MET = ("linear","quadratica","boost")
SEMENTES = np.arange(50,210)
CAL = SEMENTES[::2]+np.random.default_rng(100010).integers(2,size=80)


def ler():
    arquivos = sorted((ROOT/"saidas/lote/json").rglob("*.json"))
    registros, origem, estat = {}, {}, Counter()
    for arq in arquivos:
        j = json.loads(arq.read_text())
        p = Path(j["arquivo"])
        if p.parent.name not in ("lote","colab_0") or j["metodo"] not in MET:
            continue
        i = int(p.stem.split("_")[-1])
        if i not in SEMENTES or j["familia"] not in FAM or j["geom"] not in GEO:
            continue
        chave = j["metodo"],j["geom"],j["familia"],i
        val = np.array([j[k] for k in ("cl_limpo","cl_mit","cl_oraculo")])
        assert val.shape == (3,12) and np.isfinite(val).all()
        if chave in registros:
            estat["duplicados"] += 1
            estat["duplicados_divergentes"] += int(not np.allclose(val,registros[chave],rtol=1.e-6,atol=1.e-12))
            if p.parent.name != "lote":
                continue
        registros[chave] = val
        origem[chave] = str(arq.relative_to(ROOT))
    limpos = np.stack([registros["linear","aleatorias","limpo",i][0] for i in SEMENTES])
    for k, v in registros.items():
        np.testing.assert_allclose(v[0],limpos[k[-1]-50],rtol=1.e-6,atol=1.e-12)
    return registros, origem, estat


def potencia(t,n,fator=None):
    f, h = t["fpix"], t["hpix"]
    peso = None if fator is None else 1/fator
    y = E.sobredensidade(n,f,peso)
    cl = E.pseudo_cl(256,h,y,f,300)-E.ruido_poisson(n,f,256,peso)
    return E.binar(cl,B)[1]


def escore(i, lmax=767):
    """Derivada de log p(a) por log da variância, agrupada por banda."""
    rng = np.random.default_rng(np.random.SeedSequence(int(i)).spawn(1)[0])
    tam = hp.Alm.getsize(lmax)
    a = rng.standard_normal(tam)**2
    b = rng.standard_normal(tam)**2
    # Para m=0 apenas a primeira normal é usada.
    b[:lmax+1] = 1.
    ell = hp.Alm.getlm(lmax)[0]
    soma = np.bincount(ell, .5*(a+b-2))
    return np.array([soma[i:j].sum() for i,j in zip(B,B[1:])])


def reconstruir(out, registros):
    with np.load(ROOT/"saidas/mocks/bin1/geometria.npz") as z:
        t = {k:z[k] for k in ("hpix","fpix","cl_gauss")}
    pasta = out/"escores"
    pasta.mkdir(exist_ok=True)
    for i in SEMENTES:
        dest = pasta/f"{i}.npz"
        if not dest.exists():
            z = mocks.simular(t["hpix"],t["fpix"],256,4.3095080590833605,t["cl_gauss"],{},int(i))
            np.savez(dest,cl=potencia(t,z["n_limpo"]),score=escore(i))
        with np.load(dest) as a:
            v = registros["linear","aleatorias","limpo",i][0]
            np.testing.assert_allclose(a["cl"],v,rtol=1.e-6,atol=1.e-12)
        if (i-49)%20==0:
            print(i-49,"céus conferidos",flush=True)
