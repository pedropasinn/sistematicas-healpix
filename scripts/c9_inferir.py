"""Inferência, teste dos cortes antes de abrir os resultados observados e diagnóstico real."""
import json
import sys
import numpy as np
import pandas as pd
from src.fnl import OUT, CAL, VAL, NS, METODOS, F, FAMILIAS, EDGES, PAIRS
from src.fnl.ajuste import GRID,modelo,perfil,resultados,momentos


def aplicar(cal,vet,reais):
    perfis={}
    tab=[]
    transfer=[]
    for ins,ns in enumerate(NS):
        for im,metodo in enumerate(METODOS):
            amostra=(cal[:,:,0,ins,0],cal[:,:,0,ins,im])
            if metodo.startswith("peso"):
                base,R,e=momentos(amostra,metodo)
                for a,b,c in np.ndindex(R.shape):
                    i,j=PAIRS[c]+1
                    transfer.append(dict(ns=ns,metodo=metodo,f=F[a],lmin=EDGES[b],lmax=EDGES[b+1]-1,
                                         i=i,j=j,R=R[a,b,c],extra=e[a,b,c],base=base[a,b,c]))
            for nb,k in [(1,1),(4,10)]:
                if nb==1 and metodo in ("c16","c18"):
                    continue
                chave=dict(ns=ns,metodo=metodo,bins=nb)
                mod=modelo(amostra,metodo,k)
                if reais:
                    x=vet[None,ins,im,:,:k]
                else:
                    x=vet[:,:,:,ins,im,:,:k].reshape(-1,len(EDGES)-1,k)
                chi,A,den=perfil(x,mod)
                df=pd.DataFrame(resultados(chi,A,den)).assign(**chave)
                if reais:
                    nome=f"{ns}_{metodo}_{nb}"
                    perfis[nome]=np.c_[chi[0]-chi.min(),A[0],1/np.sqrt(den)]
                    chi0,A0,den0=perfil(x,modelo(amostra,metodo,k,False))
                    df["sem_pop"]=GRID[chi0.argmin()]
                    df["delta_chi2_0"]=chi[0,len(GRID)//2]-chi.min()
                    df["conjunto68"]=[json.dumps([[float(a[0]),float(a[-1])] for a in
                        np.split(GRID[chi[0]<=chi.min()+1],np.where(np.diff(GRID[chi[0]<=chi.min()+1])>.51)[0]+1)])]
                else:
                    ii,j,l=np.indices(vet.shape[:3]).reshape(3,-1)
                    df["seed"]=np.array(VAL)[ii]
                    df["verdade"]=np.array(F)[j]
                    df["familia"]=np.array(FAMILIAS)[l]
                    df["cobre"]=chi[np.arange(len(df)),np.searchsorted(GRID,df.verdade)]<=df.minimo+1
                tab.append(df)
                print(chave,flush=True)
    if reais:
        np.savez_compressed(OUT/"perfis.npz",grade=GRID,**perfis)
    else:
        pd.DataFrame(transfer).to_csv(OUT/"transferencia.csv",index=False)
    return pd.concat(tab,ignore_index=True)


def avaliar(d):
    idx=["ns","bins","verdade"]
    grupos=idx+["metodo","familia"]
    assert len(d)==24*len(VAL)*len(F)*len(FAMILIAS)
    g=d.groupby(grupos)
    r=g.agg(n=("fnl","size"),media=("fnl","mean"),sigma=("fnl","std"),ep=("fnl","sem"),
            cobertura=("cobre","mean"),largura=("largura","median"),borda=("borda","sum"),
            A=("A","mean"),ilhas=("ilhas",lambda v:(v>1).mean())).reset_index()
    assert (r.n==len(VAL)).all()
    base=r.query("metodo=='bruto' and familia=='limpo'")[idx+["sigma"]].rename(columns={"sigma":"ref"})
    r=r.merge(base,on=idx,validate="many_to_one")
    r["vies"]=r.media-r.verdade
    r["z"]=r.vies/r.sigma
    r["custo"]=r.sigma/r.ref
    r["ok_vies"]=r.z.abs()<.2
    r["ok_cob"]=r.cobertura.between(.55,.8)
    r["ok_sigma"]=r.custo<=1.2
    r["passa"]=r.ok_vies&r.ok_cob&r.ok_sigma
    r.to_csv(OUT/"criterios.csv",index=False)
    r["abs_z"]=r.z.abs()
    q=r.query("familia!='aditiva'").groupby(["ns","bins","metodo"])
    a=q.agg(passam=("passa","sum"),total=("passa","size"),vies=("ok_vies","sum"),
            cob=("ok_cob","sum"),sigma=("ok_sigma","sum"),pior_z=("abs_z","max"),
            min_cob=("cobertura","min"),max_cob=("cobertura","max"),maior_custo=("custo","max")).reset_index()
    a["aprovado"]=a.passam==a.total
    a.to_csv(OUT/"veredito.csv",index=False)


def main():
    reais="--dados" in sys.argv
    cal=np.stack([np.load(OUT/f"bandas_v2/{i}.npy") for i in CAL])
    if reais:
        gate=pd.read_csv(OUT/"veredito.csv")
        df=aplicar(cal,np.load(OUT/"bandas_v2/dados.npy"),True)
        df=df.merge(gate[["ns","metodo","bins","aprovado"]],on=["ns","metodo","bins"],validate="one_to_one")
        df.to_csv(OUT/"dados.csv",index=False)
    else:
        vet=np.stack([np.load(OUT/f"bandas_v2/{i}.npy") for i in VAL])
        df=aplicar(cal,vet,False)
        df.to_csv(OUT/"estimativas.csv",index=False)
        avaliar(df)


if __name__=="__main__":
    main()
