"""Precisão relativa com reamostragem pareada e diagnósticos cruzados."""
import numpy as np
import pandas as pd
from src.fnl import OUT,CAL,F,NS,METODOS,PAIRS,EDGES


def main():
    rng=np.random.default_rng(90177)
    d=pd.read_csv(OUT/"estimativas.csv")
    q=pd.read_csv(OUT/"criterios.csv")
    linhas=[]
    for (ns,metodo,f),g in d.query("familia=='limpo'").groupby(["ns","metodo","verdade"]):
        u=g.pivot(index="seed",columns="bins",values="fnl")
        if 1 not in u:
            continue
        ratio=u[4].std()/u[1].std()
        am=rng.integers(0,len(u),size=(4000,len(u)))
        res=u[4].to_numpy()[am].std(1)/u[1].to_numpy()[am].std(1)
        lo,hi=np.quantile(1-res,[.025,.975])
        linhas.append(dict(ns=ns,metodo=metodo,f=f,sigma1=u[1].std(),sigma4=u[4].std(),
                           reducao=1-ratio,inf=lo,sup=hi))
    pd.DataFrame(linhas).to_csv(OUT/"ganhos.csv",index=False)
    g=d.query("familia=='limpo'")[["ns","bins","seed","verdade","metodo","fnl"]]
    v=d.merge(g,on=["ns","bins","seed","verdade","metodo"],suffixes=("","_limpo"))
    v["delta"]=v.fnl-v.fnl_limpo
    idx=["ns","bins","verdade","metodo","familia"]
    v.groupby(idx).delta.agg(["mean","sem","std"]).reset_index().to_csv(OUT/"pareados.csv",index=False)
    c=np.stack([np.load(OUT/f"bandas_v2/{i}.npy") for i in CAL])[:,:,0]
    linhas=[]
    for i,f in enumerate(F):
        for j,ns in enumerate(NS):
            x=c[:,i,j,METODOS.index("p18")]
            for b,l in enumerate(EDGES[:-1]):
                y=x[:,b,PAIRS[:,0]==PAIRS[:,1]]
                r=np.corrcoef(y.T)
                for a,k in PAIRS:
                    if k>a:
                        linhas.append(dict(f=f,ns=ns,lmin=l,i=a+1,j=k+1,cor=r[a,k]))
    pd.DataFrame(linhas).to_csv(OUT/"correlacao.csv",index=False)
    # Um controle pode saturar a borda em todos os céus. Nesse caso o viés
    # normalizado diverge e a célula permanece reprovada no quadro final.
    assert np.isfinite(q[["sigma","custo"]].to_numpy()).all()
    assert np.isfinite(q.loc[q.sigma>0,"z"]).all()
    deg=q[q.sigma==0]
    assert (deg.borda==deg.n).all() and not deg.passa.any()


if __name__=="__main__":
    main()
