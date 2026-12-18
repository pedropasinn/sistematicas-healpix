"""Replica localmente seis céus do Colab, sem substituir os arquivos recebidos."""
import numpy as np
import pandas as pd
from scripts import c14_lote as sim
from src.fnl.rodada14 import OUT,PACK,P


def main():
    sim.out=OUT/"replica"
    sim.out.mkdir(exist_ok=True)
    sim.P=P
    with np.load(PACK/"insumos.npz") as a:
        for k in a.files:
            setattr(sim,k,a[k])
    sim.menos=np.minimum(1,sim.F)
    sim.mais=np.maximum(sim.F-1,0)
    sim.ncell=sim.j.max()+1
    linhas=[]
    for k,f in enumerate(P["f"]):
        i=24*(9+k%3)+k
        s=P["inicio"]+k*P["passo_seed"]+i
        sim.simular((k,i))
        with np.load(sim.out/f"{s}.npz") as x,np.load(OUT/f"lote/{s}.npz") as y:
            assert x["seed"]==y["seed"]==s and x["fnl"]==y["fnl"]==f
            for nome in ("n","see"):
                u=x[nome].astype(int)-y[nome]
                linhas.append(dict(seed=s,fnl=f,campo=nome,diferentes=np.count_nonzero(u),
                                  total=u.size,max_abs=abs(u).max()))
    t=pd.DataFrame(linhas)
    print(t.to_string(index=False))
    t.to_csv(OUT/"replica.csv",index=False)


if __name__=="__main__":
    main()
