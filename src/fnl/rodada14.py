"""Insumos cegos para C14. Sem acesso a contagens de galáxias observadas."""
import json
from pathlib import Path
import numpy as np
import fitsio
from src import dados
from src.fnl import ROOT,OUT as C9
from src.fnl.ceus import geometrias
from src.fnl.naolinear12 import modelos

P=json.loads(Path(__file__).with_name("plano14.json").read_text())
OUT=ROOT/"saidas/c14"
PACK=OUT/"pacote"
C12=ROOT/"saidas/c12"
REG=["norte","decals","des"]


def geometria():
    with np.load(C9/"nativo_0/geometria.npz") as a:
        t={k:a[k] for k in ("hpix","fpix","regiao")}
    h=t["hpix"]
    f=t["fpix"]
    cols=["HPXPIXEL"]+[x for x in dados.MAPAS if x!="estrelas"]
    d=fitsio.read(dados.TABELA,columns=cols)
    j=np.argsort(d["HPXPIXEL"])
    d=d[j[np.searchsorted(d["HPXPIXEL"][j],h)]]
    np.testing.assert_array_equal(d["HPXPIXEL"],h)
    def mapa(k):
        if k=="estrelas":
            return dados._estrelas_256(h)
        if k in dados.PROFUNDIDADES:
            return dados._mag_profundidade(d[k])
        return d[k].astype(float)
    with np.load(ROOT/"saidas/c3/atributos.npz") as z:
        mask=np.isin(h,z["hpix"])
        np.testing.assert_array_equal(h[mask],z["hpix"])
        q=z["x"][:,[list(z["nomes"]).index("seeing_q10_"+x) for x in "rz"]]
        vis=np.zeros((len(h),2))
        vis[mask]=q-np.average(q,weights=f[mask],axis=0)
    # Razões dos ruídos projetados de C12 recuperam as quatro taxas de C9.
    r=np.load(C12/"ruidos.npz")["p18"][0,[0,4,7,9]]
    mu=json.loads((C9/"nativo_0/meta.json").read_text())["config"]["nbar_por_pixel"]*r[0]/r
    t.update(nside=256,n=np.zeros(len(f)),s=np.column_stack([*[mapa(k) for k in dados.MAPAS],vis]),
             nomes=dados.MAPAS,m=mask,taxa=mu)
    g=geometrias(t)
    a=g[64]
    reg=np.column_stack([a["media"](t["regiao"]==k) for k in REG]).argmax(1)
    chave,j64=np.unique(g[32]["pai"]*3+reg,return_inverse=True)
    t.update(j64=j64,j=j64[a["inv"]],reg=chave%3,pai=chave//3)
    return t,g


def fatores(t):
    inj,_=modelos(t)
    f=t["fpix"]
    def std(x):
        y=x-np.average(x,weights=f)
        return y/np.sqrt(np.average(y*y,weights=f))
    e,d,z=[std(t["s"][:,t["nomes"].index(k)]) for k in ("EBV","GALDEPTH_Z","PSFSIZE_Z")]
    E,D,Z=[np.clip(v,-4,4) for v in (e,d,z)]
    from scipy.special import expit
    o=(.85+.15*expit(3*(D+.5)))*np.exp(-.04*E+.025*Z*D)
    o/=np.average(o,weights=f)
    nova=1+std(np.arctan(1.4*d*e))[:,None]*[.035,.045,.055,.065]
    maps=[o,*inj["distinta"].T,*inj["interacao"].T,*nova.T]
    with np.load(ROOT/"saidas/c6/injecao_mapas.npz") as a:
        np.testing.assert_array_equal(a["hpix"],t["hpix"][t["m"]])
        for k in ["suave","celulas"]:
            v=np.ones(len(f))
            v[t["m"]]=a[k].sum(0)
            maps.append(v)
    x=np.array(maps)
    assert x.min()>0
    np.testing.assert_allclose(x@f/f.sum(),1.,atol=1.e-6)
    return x
