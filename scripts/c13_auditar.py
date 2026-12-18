"""Auditar a entrega pareada e separar as duas direções da transferência."""
import c13_colab as Q
from c13_ambiente import OUT
from c13_transporte import avaliar
from src.transferencia.lote import FAM
import hashlib
import numpy as np
import pandas as pd


def executar():
    lote = Q.DEST
    Q.DEST = OUT/"reproducao"
    Q.DEST.mkdir(exist_ok=True)
    Q.preparar()
    for i in (210,849,1489):
        Q.simular(i)
        with np.load(lote/f"q_{i:05d}.npz") as a,np.load(Q.DEST/f"q_{i:05d}.npz") as b:
            for k in ("x","y"):
                np.testing.assert_allclose(a[k],b[k],rtol=1.e-6,atol=1.e-12)
    xs,ys,linhas = [],[],[]
    cal = np.random.default_rng(130112).permutation(1280)<640
    for j,i in enumerate(range(210,1490)):
        p = lote/f"q_{i:05d}.npz"
        with np.load(p) as a:
            assert int(a["i"])==i and tuple(a["familias"])==FAM
            assert a["x"].shape==(12,) and a["y"].shape==(3,12)
            xs.append(a["x"])
            ys.append(a["y"])
            linhas.append(dict(i=i,cal=cal[j],sha=hashlib.sha256(p.read_bytes()).hexdigest()))
    xs,ys = np.array(xs),np.array(ys)
    assert np.isfinite(xs).all() and np.isfinite(ys).all()
    assert len(np.unique(xs,axis=0))==1280
    pd.DataFrame(linhas).to_csv(OUT/"entrega.csv",index=False)
    g = np.random.default_rng(130111)
    def estat(t):
        n = t.sum()
        x = xs[t,:4]
        w = np.vstack([np.ones(n),g.multinomial(n,np.full(n,1/n),5000)])/n
        return w@x,(w@ys[t,:,:4].reshape(n,12)).reshape(-1,3,4),np.sqrt(
            (w@(x.mean(1)**2)-(w@x.mean(1))**2)*n/(n-1))
    def um(c,t):
        x,y,s = c
        return (t[1]/(y[:,0]/x)[:,None,:]-t[0][:,None,:])/s[:,None,None]
    a,b = estat(cal),estat(~cal)
    ida,volta = um(a,b),um(b,a)
    rows = []
    for modo,z in (("ida",ida),("volta",volta),("simetrico",(ida+volta)/2)):
        v = z.mean(2)
        h = np.quantile(abs(v[1:]-v[0]).max(1),.95)
        for j,f in enumerate(FAM):
            rows.append(dict(modo=modo,familia=f,delta=v[0,j],ep=v[1:,j].std(ddof=1),
                             inf=v[0,j]-h,sup=v[0,j]+h,max95=abs(v[0]).max()+h))
    df = pd.DataFrame(rows)
    np.testing.assert_allclose(df.delta.tail(3),pd.read_csv(OUT/"transporte_novo.csv").delta)
    df.to_csv(OUT/"sentidos.csv",index=False)
    print(df.round(6).to_string(index=False))
    print("sigma_ref",a[2][0],b[2][0])
    print("meia largura 95% simétrica em 5 blocos de 1000 réplicas")
    print(np.quantile(abs(v[1:]-v[0]).max(1).reshape(5,1000),.95,axis=1))
    # Diagnóstico em sub-bandas com a escala própria de cada uma.
    u = ida*a[2][:,None,None]/xs[cal,:4].std(0,ddof=1)
    u += volta*b[2][:,None,None]/xs[~cal,:4].std(0,ddof=1)
    u /= 2
    print("sub-bandas centrais",u[0])
    print("EP",u[1:].std(0,ddof=1))


if __name__=="__main__":
    executar()
