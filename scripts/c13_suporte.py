"""Quanto da ondulação seria explicável com coeficientes de oráculo?"""
from c13_ambiente import OUT
import numpy as np
import pandas as pd
from src.simtreino import contexto as C, medidas as B
from src.transferencia.selecao import dicionario, MAPAS


def executar():
    t,r,q,w,s = C.dados_base(OUT)
    z,nomes,borda = dicionario(t,r,w)
    u = B.adversario(r,q,w)-1
    z -= q@(q.T@(w[:,None]*z))
    def medir(x):
        gram = x.T@(w[:,None]*x)
        b = np.linalg.pinv(gram,rcond=1.e-7)@(x.T@(w*u))
        frac = 1-w@(u-x@b)**2/(w@u**2)
        return frac,np.sqrt(w@((x@b-u)/(1+u))**2)
    linhas = []
    for j,nome in enumerate(nomes):
        fr,rms = medir(z[:,borda[j]:borda[j+1]])
        linhas.append(dict(grupo=nome,regional=j>=MAPAS,fracao=fr,rms=rms))
    df = pd.DataFrame(linhas)
    df.to_csv(OUT/"suporte.csv",index=False)
    print(df.sort_values("fracao").groupby("regional").tail(2).to_string(index=False))
    print("Todos os 45 harmônicos em conjunto",medir(z[:,borda[MAPAS]:]))
    for m in ("mapas","regional"):
        with np.load(OUT/"medidas/0_fora.npz") as a:
            esc = a[m+"_esc"]
            print(m,"disparos",(esc>=0).any(1).sum(),"nas dobras",(esc>=0).sum(),
                  "harmônicos",(esc>=MAPAS).sum(),"rms",a[m+"_rms"].mean())
            print(pd.Series(np.array(nomes)[esc[esc>=0]]).value_counts().to_string())


if __name__=="__main__":
    executar()
