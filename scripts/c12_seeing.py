"""Diagnóstico posterior da diferença 18−16. Não seleciona o modelo cosmológico."""
import numpy as np
import pandas as pd
from scripts.c12_territorios import dados
from src.fnl.ceus import preparar,geometrias
from src.fnl.rodada12 import OUT
from src.fnl.territorios12 import harmonicos,segmentar,operador


def main():
    t=preparar()
    g=geometrias(t)
    r=g[64]
    Y=harmonicos(g[32]["hpix"])
    regioes,ok,_=segmentar(t,g)
    n,refs=dados(t,r)
    f=r["fpix"]
    mu=t["taxa"][0]*16
    cob=r["media"](t["m"])
    x=np.c_[r["s"],cob]
    tab=[]
    for nome in ("total","des","gal_sul","decals"):
        for corte,keep in [("base",cob>=0),("coberta",cob>1-1e-9)]:
            m=regioes[nome]&keep
            base={}
            for mod,cols in [("p16",[]),("r",[16]),("z",[17]),("p18",[16,17]),
                             ("janela",[18]),("p18_janela",[16,17,18])]:
                if corte=="coberta" and 18 in cols:
                    continue
                X=x[:,list(range(16))+cols]
                M,_,sky,posto=operador(g,m,Y,X,"local",X.shape[1])
                a=n@M
                for l,S in [(2,slice(21)),(5,slice(21,60))]:
                    u=a[:,S]
                    norm=sky*u.shape[1]
                    shot=np.sum(f[:,None]*M[:,S]**2)/mu/norm
                    y=np.sum(u*u,axis=1)/norm-shot
                    if mod=="p16":
                        base[l]=y,u
                    ref,v=base[l]
                    dif=y-ref
                    for fnl,tr,te in refs:
                        tab.append(dict(regiao=nome,mascara=corte,modelo=mod,posto=posto,l=l,fnl=fnl,
                            area_relativa=f[m].sum()/f[regioes[nome]].sum(),real=y[0],media=y[tr].mean(),
                            z=(y[0]-y[tr].mean())/y[tr].std(ddof=1),p=(1+(y[te]>=y[0]).sum())/(1+len(y[te])),
                            delta=dif[0],prev=dif[tr].mean(),termo=np.sum((u[0]-v[0])**2)/norm,
                            cruz=2*(u[0]-v[0])@v[0]/norm,
                            p_delta=(1+(dif[te]>=dif[0]).sum())/(1+len(dif[te]))))
    pd.DataFrame(tab).to_csv(OUT/"seeing.csv",index=False)


if __name__=="__main__":
    main()
