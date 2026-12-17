"""Céus lognormais correlacionados. A primeira inovação reproduz o gerador de C1."""
import numpy as np
import healpy as hp
from src import mocks, dados, vazamento as V
from src.fnl import OUT, ROOT, F, NS, FAMILIAS


def preparar():
    tabelas=[dados.carregar_tabela(bin=i) for i in range(1,5)]
    t=tabelas[0]
    f=t["fpix"]
    h=t["hpix"]
    for v in tabelas:
        np.testing.assert_array_equal(h,v["hpix"])
        np.testing.assert_array_equal(f,v["fpix"])
    t["real"]=np.column_stack([v["n"] for v in tabelas])
    t["taxa"]=t["real"].sum(0)/f.sum()
    with np.load(ROOT/"saidas/c3/atributos.npz") as g:
        m=np.isin(h,g["hpix"])
        np.testing.assert_array_equal(h[m],g["hpix"])
        v=g["x"][:,[list(g["nomes"]).index("seeing_q10_"+b) for b in "rz"]]
        vis=np.zeros((len(f),2))
        vis[m]=v-np.average(v,weights=f[m],axis=0)
    t.update(s=np.c_[t["s"],vis],m=m)
    with np.load(ROOT/"saidas/c6/injecao_mapas.npz") as g:
        np.testing.assert_array_equal(h[m],g["hpix"])
        t["pares"]={k:g[k] for k in ("suave","celulas")}
        t["fraca"]=g["p"].item()
    return t


def contexto():
    t=preparar()
    # Geometria fixa, quatro regressões de contaminação e mesmas leis de C1.
    from scripts.gerar_mocks import GAIA, atributos
    from astropy.io import fits
    a=fits.getdata(GAIA)
    stars=np.empty(hp.nside2npix(64))
    stars[a["HPXPIXEL"]]=a["STARDENS"]
    h=t["hpix"]
    local,halo=mocks.mapas_estelares(h,256,stars)
    norte=mocks.norte_dr9(h)
    fatores=[]
    for n in t["real"].T:
        fat,_=mocks.contaminacoes(n,t["fpix"],t["s"][:,:16],*atributos(t),local,halo,norte)
        fatores.append(fat)
    return t,fatores


def ruido(seed):
    rng=np.random.default_rng(seed)
    n=hp.Alm.getsize(767)
    a=rng.standard_normal(n)+1j*rng.standard_normal(n)
    a[:768]=np.sqrt(2)*a[:768].real
    return a


def inovacoes(i):
    # C1 usa spawn(2+5)[0]. As outras inovações são fluxos distintos.
    seeds=np.random.SeedSequence(i).spawn(10)
    return [ruido(seeds[j]) for j in (0,7,8,9)]


def campos(t,i,g,validar,a=None):
    if a is None:
        a=inovacoes(i)
    for b in range(4):
        if b==0 and validar:
            yield None
            continue
        alm=hp.almxfl(a[0],g["L"][:,b,0])
        for j in range(1,b+1):
            alm+=hp.almxfl(a[j],g["L"][:,b,j])
        delta=hp.alm2map(alm,256,pol=False)[t["hpix"]]
        yield np.expm1(delta-g["var"][b]/2)


def teoria(f):
    with np.load(OUT/f"teoria_{f}.npz") as z:
        # Re e Im independentes têm variância 1. m=0 já ganhou sqrt(2) em ruido().
        return dict(L=z["L"]/np.sqrt(2.),var=((2*np.arange(768)+1)/(4*np.pi))@z["G"].diagonal(axis1=1,axis2=2))


def realizacao(t,fatores,geo,i,f,teste,a0):
    from src.seeing.injecao import injetar
    fam=FAMILIAS if teste else ["limpo"]
    nativo=t["fpix"]
    m=t["m"]
    h=geo[64]
    j=h["inv"]
    n=len(h["hpix"])
    out=np.zeros((len(fam),n,4))
    def soma(v):
        return np.bincount(j,v,minlength=n)
    for b,d in enumerate(campos(t,i,t["teo"][f],teste,a0)):
        base=t["taxa"][b]*nativo
        if teste and b==0:
            with np.load(OUT/f"nativo_{f}/mock_{i}.npz") as g:
                d=g["delta"].astype(float)
                y=g["n_limpo"]
                for k,nome in enumerate(fam[:6]):
                    out[k,:,0]=soma(g["n_"+nome])
            inj=injetar(y[m],d[m],nativo[m],t["taxa"][0],t["fraca"],t["pares"],i)
            for k,nome in enumerate(("suave","celulas"),6):
                a=y.copy()
                a[m]=inj[nome][0]
                out[k,:,0]=soma(a)
            continue
        # Somar taxas em 64 antes de amostrar é exato para Poisson.
        rng=np.random.default_rng([i,b,902])
        lam=base*(1+d)
        mu=soma(lam)
        y=rng.poisson(mu)
        out[0,:,b]=y
        if not teste:
            continue
        for k,nome in enumerate(fam[1:],1):
            if nome=="aditiva":
                prob=1-mocks.FRACAO_ESPURIA
                extra=soma(base*np.maximum(fatores[b][nome]-prob,0))
            else:
                if k>=6:
                    r=np.ones(len(j))
                    r[m]=t["pares"][("suave","celulas")[k-6]].sum(0)
                else:
                    r=fatores[b][nome]
                menor=soma(lam*np.minimum(1,r))
                prob=(menor/mu).clip(0,1)
                extra=soma(lam*np.maximum(0,r-1))
            out[k,:,b]=rng.binomial(y,prob)+rng.poisson(extra)
    return out


def geometrias(t):
    geo={n:V.rebaixar(t,n) for n in NS}
    r=geo[64]
    _,j=np.unique(hp.nest2ring(32,V.pais(r["hpix"],64,32)),return_inverse=True)
    np.testing.assert_array_equal(j[r["inv"]],geo[32]["inv"])
    geo[32]["pai"]=j
    return geo
