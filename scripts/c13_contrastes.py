"""Custo incremental dos harmônicos, com pareamento de treino e de teste."""
from c13_calibrar import OUT,NT,FAM,MODOS,carregar,empilhar,parte,ajustar,C,I
import numpy as np
import pandas as pd


def conjunto(a,m,modelo,sigma):
    b,inf = modelo
    x = a[m+"_x"]
    z = I.corrigir(a[m+"_y"],x,b)
    den = a["y0"].mean(0)
    den[0] = sigma
    f = z.copy()
    f[:,0] = 1
    f[:,1:] /= 1+(x@b)[:,1:]
    jac = -(x.T@f)/len(x)/den
    return z,(inf*jac).sum(1)


def executar():
    d = carregar()
    treino = {f:parte(d[f],slice(0,NT)) for f in FAM}
    banco = empilhar(treino,FAM)
    fit = {m:ajustar(banco,m) for m in MODOS}
    sigma = d["limpo"]["y0"][:,0].std(ddof=1)
    linhas = []
    for familia,a in d.items():
        if familia in FAM:
            a = parte(a,slice(NT,None))
        y0 = a["y0"]
        y1,dc1 = conjunto(a,"mapas",fit["mapas"],sigma)
        y2,dc2 = conjunto(a,"regional",fit["regional"],sigma)
        den = y0.mean(0)
        den[0] = sigma
        dv = (y2-y1).mean(0)/den
        res = (y2-y1-y0*dv)/den
        res[:,0] = (y2[:,0]-y1[:,0])/sigma
        cov = np.cov(res.T)/len(y0)+(dc2-dc1).T@(dc2-dc1)
        ep = np.sqrt(np.diag(cov))
        dif = a["regional_rms"]-a["mapas_rms"]
        s1 = (a["mapas_esc"]>=0).any(1)
        s2 = (a["regional_esc"]>=0).any(1)
        linha = dict(familia=familia,n=len(y0),rms=dif.mean(),ep_rms=dif.std(ddof=1)/len(dif)**.5,
                     entrou=(s2&~s1).sum(),saiu=(s1&~s2).sum(),
                     mudou=(a["mapas_esc"]!=a["regional_esc"]).any(1).sum())
        for nome,j in zip(("A","auto_2","cross_2","auto_80","cross_80"),(0,1,7,5,11)):
            linha[nome] = dv[j]
            linha["ep_"+nome] = ep[j]
        linhas.append(linha)
    df = pd.DataFrame(linhas)
    df.to_csv(OUT/"contrastes.csv",index=False)
    print(df.round(6).to_string(index=False))
    for m in MODOS:
        a = treino["nulo"]
        print(m,"acionamentos nos nulos de calibração",
              (a[m+"_esc"]>=0).any(1).sum(),"com harmônicos",(a[m+"_esc"]>=136).any(1).sum())
    c = pd.read_csv(OUT/"cruzado.csv")
    v = c.groupby(["metodo","familia"]).mean(numeric_only=True)
    for k in ("auto","cross"):
        for suf in ("","_nulo","_ativos"):
            v[k+suf] /= v["ref_"+k]
    print(v.drop(columns=["i","parte","ref_auto","ref_cross"]).round(5).to_string())
    v.to_csv(OUT/"cv_medias.csv")


if __name__=="__main__":
    executar()
