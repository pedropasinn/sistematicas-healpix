"""Única abertura das quatro colunas de contagem, após o veredito."""
import json
import hashlib
import numpy as np
import pandas as pd
import fitsio
from src import dados
from src.fnl import ROOT
from src.fnl.rodada14 import geometria,REG
from src.fnl.medidas14 import Medidas,somar
from src.fnl.neyman14 import OUT,P,F,NOS,GRID,NC,perfil,inverter,intervalos


def abrir():
    arq=OUT/"abertura.npz"
    if not arq.exists():
        t,g=geometria()
        met=Medidas(t,g)
        cols=[f"main_bin_{b}_nobj" for b in range(1,5)]
        d=fitsio.read(dados.TABELA,columns=["HPXPIXEL",*cols])
        j=np.argsort(d["HPXPIXEL"])
        h=t["hpix"]
        d=d[j[np.searchsorted(d["HPXPIXEL"][j],h)]]
        np.testing.assert_array_equal(d["HPXPIXEL"],h)
        n=np.rint(np.nan_to_num(np.column_stack([d[c] for c in cols]))).astype(np.int64)
        x=somar(n,t["j"])
        np.testing.assert_allclose(x.sum(0)/t["fpix"].sum(),t["taxa"],rtol=1.e-9)
        y=met.medir(x[None])[0]
        componentes=met.decompor(x[None,None,:,0])[0,0]
        tmp=arq.with_suffix(".part.npz")
        np.savez(tmp,y=y,componentes=componentes)
        tmp.replace(arq)
    with np.load(arq) as z:
        return z["y"],z["componentes"]


def main():
    for line in (OUT/"congelado.sha256").read_text().splitlines():
        h,k=line.split()
        assert hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==h
    v=json.loads((OUT/"veredito.json").read_text())
    assert len(pd.read_csv(OUT/"validacao.csv"))==210
    assert len(pd.read_csv(OUT/"decomposicao.csv"))==108
    assert len(pd.read_csv(OUT/"transferencia.csv"))==252
    assert (OUT/"auditoria.json").exists()
    y,componentes=abrir()
    registros=[]
    nos=[]
    for m,nome in enumerate(P["mapas"]):
        c,A=perfil(y[m],m)
        with np.load(OUT/f"perfis_{nome}.npz") as z:
            q=z["q"]
            ct=z["corte"]
        aceita,t,n=inverter(c,q)
        p=(1+np.sum(ct[np.arange(len(F)),:,NOS]>=c[NOS,None],axis=1))/(1+NC)
        for k,f in enumerate(F):
            nos.append(dict(metodo=nome,fnl=f,lr=c[NOS[k]]-c.min(),limite=q[k],
                            aceita=aceita[k],A=A[NOS[k]],p_ajuste=p[k]))
        interval=intervalos(t)
        assert len(interval)==n
        apto=(nome=="mista" and v["permite_inferencia"] and bool(np.any(aceita&(p>=.05))))
        registros.append(dict(metodo=nome,exploratorio=GRID[c.argmin()],A=A[c.argmin()],
                  aceita=F[aceita].tolist(),interpolado=interval,p_max=p.max(),apto=apto))
    pd.DataFrame(registros).to_csv(OUT/"diagnostico.csv",index=False)
    pd.DataFrame(nos).to_csv(OUT/"dados_nos.csv",index=False)
    linhas=[]
    for k,r in enumerate(REG):
        for l,ell in enumerate((2,5)):
            a,b,d,x,ruido=componentes[k,l]
            linhas.append(dict(regiao=r,l=ell,p16=a,p18=b,d2=d,cruz=x,ruido=ruido,delta=b-a))
    pd.DataFrame(linhas).to_csv(OUT/"dados_seeing.csv",index=False)


if __name__=="__main__":
    main()
