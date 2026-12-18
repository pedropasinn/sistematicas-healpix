"""Decomposição exata da variância fatorial em pares distintos de subpixels."""
from pathlib import Path
import numpy as np
import pandas as pd
import healpy as hp

root=Path(__file__).resolve().parents[1]
out=root/'saidas/c11'
c8=root/'saidas/c8'


def medir():
    f=np.load(c8/'entrada/ns256.npz')
    e,h,g=f['e'],f['hpix'],f['g']
    x=np.c_[np.ones(len(e)),f['x'],g]
    X=x@np.linalg.pinv((x.T*e)@x)
    geom=np.load(root/'saidas/mocks/bin1/geometria.npz')
    rank=np.argsort(geom['hpix'])
    order=rank[np.searchsorted(geom['hpix'][rank],h)]
    np.testing.assert_array_equal(geom['hpix'][order],h)
    emp=np.load(c8/'formas.npz')['g'][0,order]
    emp/=np.average(emp,weights=e)
    nest=hp.ring2nest(256,h)
    p=pd.read_csv(c8/'pureza.csv').iloc[0]
    def medidas(n,p=0.,molde=g):
        gal=n-e*p*molde
        norm=gal.sum()/e.sum()
        r=gal-e*(X@(x.T@gal))
        auto=(r@r-n.sum())/norm**2
        vals={'auto256':auto}
        for ns in (128,64,32,16):
            parent=np.bincount(nest//(256//ns)**2,r)
            new=(parent@parent-n.sum())/norm**2
            vals[f'cruzado{ns}']=new-auto
            vals[f'auto{ns}']=new
            auto=new
        return vals
    rows=[]
    for i in range(50):
        with np.load(root/f'saidas/mocks/bin1/mock_{i:04d}.npz') as mock:
            rows.append(medidas(mock['n_limpo'][order].astype(float)))
    obs=pd.DataFrame(rows)
    data=f['real'].astype(float)
    real=pd.DataFrame(dict(gaia=medidas(data,p.p),zero=medidas(data),
                           empirica=medidas(data,p.p,emp),limite=medidas(data,p.p+3*p.sd,emp)))
    res=real.div(obs.mean(),axis=0)
    res['dp']=obs.std()/obs.mean()
    res['ref']=obs.mean()
    res['fracao256']=obs.auto256.mean()/obs.mean()
    # Impõe A=1 no termo do mesmo pixel nativo, mantendo todos os pares cruzados.
    res['sem_excesso256']=res.gaia-(res.gaia.auto256-1)*res.fracao256
    res.loc[res.index.str.startswith('cruzado'),['sem_excesso256','fracao256']]=np.nan
    print(res.round(6).to_string())
    res.to_csv(out/'pares.csv')
    obs.to_csv(out/'pares_mocks.csv',index=False)


def formas():
    df=pd.read_csv(out/'bandas.csv')
    linhas=[]
    for ns,gr in df.groupby('ns'):
        gr=gr[~gr.lmax.sub(gr.lmin).isin([119,179]) | (gr.lmin>=360)]
        cols=[f'm{i}' for i in range(50)]
        cov=np.cov(gr[cols].values)
        P=np.linalg.inv(cov)
        y=gr.gaia.values
        w=np.ones(len(y))
        for nome,F in [('constante',[w]),('branco',[w,1/gr.sn.values])]:
            X=np.array(F).T
            V=np.linalg.inv(X.T@P@X)
            coef=V@X.T@P@y
            dif=y-X@coef
            linhas.append(dict(ns=ns,modelo=nome,A=coef[0],dp_A=np.sqrt(V[0,0]),q=coef[-1] if len(F)>1 else 0.,
                        dp_q=np.sqrt(V[-1,-1]) if len(F)>1 else 0.,chi2=dif@P@dif,gl=len(y)-len(coef)))
    df=pd.DataFrame(linhas)
    print(df.to_string(index=False))
    df.to_csv(out/'forma.csv',index=False)


if __name__=='__main__':
    medir()
    formas()
