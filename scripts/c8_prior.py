"""Espectroscopia simulada externa. Salva observações antes da inferência."""
from c8_ambiente import OUT
import numpy as np
import pandas as pd


def simular():
    rows=[]
    for k,fam in enumerate(('limpo','nao_linear','aditiva','gemeo')):
        for i in range(50):
            n=10000
            y=np.random.default_rng([887,i,k]).binomial(n,.03 if fam=='aditiva' else 0.)
            sd=np.sqrt((y+.5)*(n-y+.5)/((n+1.)**2*(n+2.))+.0005**2)
            rows.append(dict(familia=fam,i=i,mu=y/n,sd=sd,n=n,estrelas=y))
    return pd.DataFrame(rows)


if __name__=='__main__':
    df=simular()
    print(df.groupby('familia').agg({'mu':['mean','std'],'sd':'mean'}))
    if (OUT/'pureza.csv').exists():
        ref=pd.read_csv(OUT/'pureza.csv').query('bin==1').iloc[0]
        df.loc[len(df)]=['real',0,ref.p,ref.sd,ref.nspec,ref.nstar]
    df.to_csv(OUT/'entrada/prior.csv',index=False)
