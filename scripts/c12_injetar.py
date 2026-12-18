"""Gera as duas famílias adicionais da reserva. Executar com uma thread por processo."""
import multiprocessing as mp
import pandas as pd
import numpy as np
from src.fnl.rodada12 import OUT,RESERVA
from src.fnl.ceus import preparar,geometrias,teoria
from src.fnl.naolinear12 import simular,modelos


def rodar(i):
    simular(t,g,teo,inj,i)


if __name__=="__main__":
    (OUT/"injetados").mkdir(exist_ok=True)
    t=preparar()
    g=geometrias(t)
    teo=teoria(0)
    inj,_=modelos(t)
    tab=[]
    for nome,y in inj.items():
        for b,v in enumerate(y.T,1):
            tab.append(dict(familia=nome,bin=b,rms=np.sqrt(np.average((v-1)**2,weights=t["fpix"])),
                            minimo=v.min(),maximo=v.max()))
    pd.DataFrame(tab).to_csv(OUT/"injecoes.csv",index=False)
    with mp.get_context("fork").Pool(3) as pool:
        for num,_ in enumerate(pool.imap_unordered(rodar,RESERVA),1):
            if num%40==0:
                print(num,len(RESERVA),flush=True)
