"""Calibração simétrica em duas partes fixas. Bootstrap de sementes pareadas."""
from c13_ambiente import OUT
import numpy as np
import pandas as pd
from src.transferencia import lote as L


def avaliar(x,y,cal,seed=130111):
    # Reamostrar os dois conjuntos sem mover uma cópia do céu para o outro lado.
    rng = np.random.default_rng(seed)
    def estat(m):
        n = m.sum()
        a,b = x[m,:4],y[m,:,:4].reshape(n,12)
        w = np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),5000)])/n
        mx = w@a
        sd = np.sqrt((w@(a.mean(1)**2)-mx.mean(1)**2)*n/(n-1))
        return mx,(w@b).reshape(-1,3,4),sd
    a,b = estat(cal),estat(~cal)
    def trocar(t,v):
        r = t[1][:,0]/t[0]
        return (v[1]/r[:,None,:]-v[0][:,None,:]).mean(2)/t[2][:,None]
    z = (trocar(a,b)+trocar(b,a))/2
    h = np.quantile(abs(z[1:]-z[0]).max(1),.95)
    return pd.DataFrame(dict(familia=L.FAM,delta=z[0],ep=z[1:].std(0,ddof=1),
                             inf=z[0]-h,sup=z[0]+h,max95=abs(z[0]).max()+h))


if __name__=="__main__":
    reg,_,_ = L.ler()
    for geo in L.GEO:
        a = np.array([[reg["quadratica",geo,f,i] for f in L.FAM] for i in L.SEMENTES])
        if geo=="aleatorias":
            for i in (50,51,52):
                with np.load(OUT/f"quadratica/q_{i:05d}.npz") as d:
                    np.testing.assert_allclose(a[i-50,0,0],d["x"],atol=1.e-12,rtol=1.e-6)
                    np.testing.assert_allclose(a[i-50,:,1],d["y"],atol=1.e-12,rtol=1.e-6)
        df = avaliar(a[:,0,0],a[:,:,1],np.isin(L.SEMENTES,L.CAL))
        print(geo,df.to_string(index=False))
        df.to_csv(OUT/f"transporte_{geo}.csv",index=False)
    paths = [OUT/f"quadratica/q_{i:05d}.npz" for i in range(210,1490)]
    if all(p.exists() for p in paths):
        x,y = [],[]
        for i,p in enumerate(paths,210):
            with np.load(p) as d:
                assert int(d["i"])==i and tuple(d["familias"])==L.FAM
                x.append(d["x"])
                y.append(d["y"])
        cal = np.random.default_rng(130112).permutation(len(x))<640
        df = avaliar(np.array(x),np.array(y),cal)
        df.to_csv(OUT/"transporte_novo.csv",index=False)
        print(df.to_string(index=False))
