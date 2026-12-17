"""Likelihood de C2. Colunas de visita com suporte limitado ao Sul."""
import numpy as np
import pandas as pd
from src import conjunta_linear as C
from src.seeing import OUT, P10, V, sul

GRADE = np.arange(.15,2.601,.015)


def geometria(t, area):
    if area=="sul":
        u = sul(t)
    elif area=="todos":
        v = np.zeros((len(t["n"]),2))
        m = t["m"]
        v[m] = t["visitas"]-np.average(t["visitas"],weights=t["fpix"][m],axis=0)
        u = dict(t, s=np.c_[t["s"], v], nomes=t["nomes"]+list(P10))
    else:
        raise ValueError(area)
    r = V.rebaixar(u,32)
    # A taxa dos mocks é a do céu completo. Preservar a mesma régua no recorte.
    mu = t["n"].sum()/t["fpix"].sum()*64*r["fpix"]
    return u, r, mu


def matrizes(u,r,mu,gauss=False):
    cl = u["cl"][:192] if gauss else u["cl"]
    S = C.sinal(u,r,cl)
    print("covariância",len(S),gauss,flush=True)
    d,w = C.diagonalizar(S, 1/mu)
    x = r["s"]-np.average(r["s"],weights=mu,axis=0)
    Z = np.c_[np.ones(len(d)),x/np.sqrt(np.average(x*x,weights=mu,axis=0))]
    return d,w,w@Z


def inferir(chaves,y,d,w,z,modelos=(0,16,18)):
    casos = {p:(np.arange(p+1),np.zeros(p+1)) for p in modelos}
    curvas = C.curvas(d,z,w@y,casos,GRADE)
    return pd.DataFrame([dict(familia=fam,i=i,metodo=p,**C.estimar(GRADE,c))
                         for p in modelos for (fam,i),c in zip(chaves,curvas[p].T)])


def resumo(df):
    linhas = []
    for (area,fam),g in df.groupby(["area","familia"]):
        tab = g.pivot(index="i",columns="metodo",values="A")
        larg = g.groupby("metodo").largura.mean()
        d = tab[18]-tab[16]
        linha = dict(area=area,familia=fam,n=len(tab),dif=d.mean(),ep=d.sem(),dp=d.std(),
                     q025=d.quantile(.025),q975=d.quantile(.975),custo=larg[18]/larg[16]-1)
        for p in (0,16,18):
            v = tab[p]
            linha.update({f"A{p}":v.mean(),f"ep{p}":v.sem(),f"larg{p}":larg[p],
                          f"cob{p}":g[g.metodo==p].cobre.mean() if fam!="dados" else np.nan})
        linhas.append(linha)
    return pd.DataFrame(linhas)
