"""Transferência do bin 1. Limites derivados exclusivamente das 160 sementes por ponto."""
import numpy as np
import pandas as pd
from src.fnl.rodada14 import REG
from src.fnl.neyman14 import OUT,F,NC,NT,ler

CENARIOS=["limpo","suave","celulas"]


def rmse(v):
    return np.sqrt(np.mean(v**2))


def main():
    y=ler("see")
    np.testing.assert_allclose(y[...,1]-y[...,0],y[...,2:].sum(-1),atol=1e-15)
    decom=[]
    resp=[]
    detalhe=[]
    for k,f in enumerate(F):
        for j,reg in enumerate(REG):
            for l,ell in enumerate([2,5]):
                u=y[k,:,:,j,l]
                treino=u[:NC]
                teste=u[NC:]
                ref=teste[:,0,0]
                sigma=ref.std(ddof=1)
                den=treino[:,0,0].mean()
                T=treino[:,:,1].mean(0)/den
                for a,nome in enumerate(CENARIOS):
                    A,B,D,X,R=teste[:,a].T
                    tags=dict(fnl=f,regiao=reg,l=ell,cenario=nome)
                    E=B-A
                    decom.append(dict(**tags,n=NT,p16=A.mean(),p18=B.mean(),d2=D.mean(),cruz=X.mean(),
                        ruido=R.mean(),aumento=E.mean(),ep=E.std(ddof=1)/np.sqrt(NT),
                        sobe=(E>0).sum(),sobe_sem_ruido=(X+D>0).sum(),
                        cruz_positivo=(X>0).sum(),cruz_alto=(X>=3.44e-5).sum(),max_cruz=X.max(),
                        q95_cruz=np.quantile(X,.95),aumento_alto=(E>=10.203e-5).sum()))
                    detalhe.append(pd.DataFrame(dict(**tags,i=np.arange(NT)+NC,p16=A,p18=B,
                                         d2=D,cruz=X,ruido=R,delta=E)))
                    for b,origem in enumerate(CENARIOS):
                        if a==0 and b!=0:
                            continue
                        valida=T[b]>0 and den>0 and np.isfinite(T[b])
                        d=B/T[b]-ref if valida else np.full(NT,np.nan)
                        erro=B-ref
                        z=d.mean()/sigma
                        resp.append(dict(**tags,calibracao=origem,T=T[b],ref16=den,
                            media18=treino[:,b,1].mean(),sigma16=sigma,
                            sem=erro.mean(),depois=d.mean(),ep=d.std(ddof=1)/np.sqrt(NT),
                            antes_sigma=erro.mean()/sigma,depois_sigma=z,
                            rmse_antes=rmse(erro),rmse_depois=rmse(d),razao_rmse=rmse(d)/rmse(erro),
                            T_ok=valida,vies_ok=abs(z)<.2,rmse_ok=rmse(d)<=rmse(erro)))
    tab=pd.DataFrame(resp)
    tab["passa"]=tab.T_ok&tab.vies_ok&tab.rmse_ok
    tab.to_csv(OUT/"transferencia.csv",index=False)
    pd.DataFrame(decom).to_csv(OUT/"decomposicao.csv",index=False)
    pd.concat(detalhe).to_csv(OUT/"componentes.csv.gz",index=False)
    print(tab.query("regiao=='des'").groupby(["cenario","calibracao"])[["vies_ok","rmse_ok","passa"]].sum())


if __name__=="__main__":
    main()
