"""Congelar as respostas usando exclusivamente o banco de calibração."""
from c13_calibrar import OUT,NT,FAM,MODOS,INICIO,ajustar,controle,empilhar,C,E
import numpy as np
import pandas as pd

def executar():
    treino = {}
    chave = C.carregar(OUT/"config.npz")["chave"]
    for f in FAM:
        lotes = []
        for k in range(INICIO,INICIO+NT,32):
            a = C.carregar(OUT/"medidas"/f"{k}_{f}.npz")
            assert str(a.pop("chave"))==str(chave)
            a["id"] = np.arange(k,k+32)
            lotes.append(a)
        treino[f] = {k:np.concatenate([v[k] for v in lotes]) for k in lotes[0]}
    banco = empilhar(treino,FAM)
    linhas = []
    for m in MODOS:
        coef,_ = ajustar(banco,m)
        nulo,_ = controle(treino["nulo"],m)
        ativos,_ = ajustar(treino["nulo"],m,True)
        path = OUT/f"congelado_{m}.npz"
        if path.exists():
            anterior = C.carregar(path)
            assert str(anterior["chave"])==str(chave)
            for k,v in (("coef",coef),("nulo",nulo),("ativos",ativos)):
                np.testing.assert_allclose(anterior[k],v,atol=1.e-10)
        else:
            E.gravar(path,chave=chave,coef=coef,nulo=nulo,ativos=ativos)
        for f,a in treino.items():
            esc = a[m+"_esc"]
            linhas.append(dict(metodo=m,familia=f,n=len(esc),acionou=(esc>=0).any(1).sum(),
                               todas=(esc>=0).all(1).sum(),harmonico=(esc>=136).any(1).sum(),
                               amp_media=a["amp"].mean(),rms_estimado=a[m+"_rms"].mean()))
    v = pd.DataFrame(linhas)
    v.to_csv(OUT/"treino.csv",index=False)
    print(v.to_string(index=False))

if __name__=="__main__":
    executar()
