"""Diagnóstico do modelo fixando f no máximo do intervalo calibrado."""
import numpy as np
import pandas as pd
from src.fnl import OUT,CAL,VAL,NS,METODOS,F,PAIRS,EDGES
from src.fnl.ajuste import modelo,perfil,GRID


def main():
    pasta=OUT/"bandas_v2"
    cal=np.stack([np.load(pasta/f"{i}.npy") for i in CAL])
    reais=np.load(pasta/"dados.npy")
    dados=pd.read_csv(OUT/"dados.csv")
    vet=np.stack([np.load(pasta/f"{i}.npy")[F.index(25),0] for i in VAL])
    linhas=[]
    res=[]
    for d in dados.itertuples():
        k=1 if d.bins==1 else 10
        j=NS.index(d.ns)
        m=METODOS.index(d.metodo)
        inp=cal[:,:,0,j,0],cal[:,:,0,j,m]
        mod=modelo(inp,d.metodo,k)
        mu,covs,t,sd=mod
        x=reais[j,m,:,:k]
        sel=GRID[abs(GRID)<=25]
        chi,A,den=perfil(x[None],mod,sel)
        v=np.vstack([x.reshape(1,-1),vet[:,j,m,:,:k].reshape(len(VAL),-1)])/sd-t
        pr=np.linalg.inv(covs[1])
        u=mu[1]
        a=((v@pr@u)/(u@pr@u)).clip(.15,2.6)
        e=v-a[:,None]*u
        q=np.einsum("bi,bi->b",e@pr,e)
        info=dict(ns=d.ns,bins=d.bins,metodo=d.metodo)
        linhas.append(dict(**info,f_cal=sel[chi.argmin()],A25=a[0],q25=q[0],med=np.median(q[1:]),
                           maximo=q[1:].max(),excedem=int((q[1:]>=q[0]).sum())))
        for i,r in enumerate(e[0]/np.sqrt(np.diag(covs[1]))):
            b,z=divmod(i,k)
            res.append(dict(**info,lmin=EDGES[b],lmax=EDGES[b+1]-1,i=PAIRS[z,0]+1,
                            j=PAIRS[z,1]+1,residuo=r,dado=x[b,z],modelo=(a[0]*u[i]+t[i])*sd[i]))
    pd.DataFrame(linhas).to_csv(OUT/"ajuste_25.csv",index=False)
    pd.DataFrame(res).to_csv(OUT/"residuos.csv",index=False)


if __name__=="__main__":
    main()
