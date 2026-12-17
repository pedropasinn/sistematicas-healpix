"""Seleção nos pais de desenvolvimento e teste único nos pais reservados."""
from itertools import combinations
import json
import numpy as np
import pandas as pd
from scipy.linalg import solve
from src.seeing import OUT, ler, logscore, P10
from src.exposicao_feats import base_gam


def ranking(x, y, f, fold, nomes):
    pares = list(combinations(range(16, len(nomes)), 2))
    scores = []
    for k in range(5):
        tr = fold != k
        B, L = base_gam(x, tr)
        tam = [len(np.unique(np.quantile(v[tr], [.01,.1,.3,.5,.7,.9,.99]))) for v in x.T]
        ids = np.repeat(np.arange(-1,len(nomes)), [1]+[n if n>1 else 0 for n in tam])
        assert len(ids)==B.shape[1]
        X = B[tr]
        e = f[tr]*(y[tr].sum()/f[tr].sum())
        g = X.T@(y[tr]-e)
        M = X.toarray()
        M *= np.sqrt(e[:, None])
        h = M.T@M+L
        del M
        beta = np.zeros((len(g),len(pares)))
        for j,(a,b) in enumerate(pares):
            u = (ids<16)|(ids==a)|(ids==b)
            beta[u,j] = solve(h[np.ix_(u,u)], g[u], assume_a="pos")
        scores.append(logscore(B[~tr]@beta,y[~tr],f[~tr]).sum(0))
        print("validação", k, flush=True)
    df = pd.DataFrame([[nomes[a],nomes[b],*s] for (a,b),s in zip(pares,np.array(scores).T)],
                      columns=["a","b",*["d"+str(i) for i in range(5)]])
    df["ganho"] = np.sum(scores,axis=0)
    return df.sort_values("ganho", ascending=False).reset_index(drop=True)


def gam(x, tr, y, f):
    B,L = base_gam(x,tr)
    X = B[tr]
    e = f[tr]*(y.sum()/f[tr].sum())
    M = X.toarray()
    M *= np.sqrt(e[:,None])
    h = M.T@M+L
    del M
    beta = np.zeros(len(h))
    for _ in range(60):
        passo = solve(h,X.T@(y-e*np.exp(X@beta))-L@beta, assume_a="pos")
        beta += passo
        if np.abs(passo).max()<1e-8:
            return B[~tr]@beta
    raise RuntimeError("Sem convergência")


def main():
    plano = json.loads((OUT/"plano.json").read_text())
    t = ler()
    m, x, nomes = t["m"], t["x"], t["atributos"]
    pais, f, y = t["pai"][m], t["fpix"][m], t["n"][m]
    ordens = np.array(plano['desenvolvimento']+plano['teste'])
    np.testing.assert_array_equal(np.sort(ordens),np.unique(pais))
    ordem = np.argsort(ordens)[np.searchsorted(np.sort(ordens),pais)]
    tr = ordem<len(plano["desenvolvimento"])
    r = ranking(x[tr], y[tr], f[tr], ordem[tr]%5, nomes)
    r.to_csv(OUT/"ranking.csv",index=False)
    print(r.head(), r[(r.a==P10[0])&(r.b==P10[1])],flush=True)
    ids = list(range(16))
    cols = {"base":ids, "selecionado":ids+[nomes.index(k) for k in r.iloc[0,:2]],
            "p10":ids+[nomes.index(k) for k in P10], "todos":list(range(46))}
    eta = np.column_stack([gam(x[:,j],tr,y[tr],f) for j in cols.values()])
    score = logscore(eta,y[~tr],f[~tr])
    df = pd.DataFrame(score,columns=cols).groupby(pais[~tr]).sum()
    df.index.name="pai"
    df.to_csv(OUT/"reserva.csv")
    rng = np.random.default_rng(61002)
    b = pd.DataFrame(rng.multinomial(len(df),np.ones(len(df))/len(df),size=10000)@df.values,columns=cols)
    a = df.sum()
    print("Npix",tr.sum(),(~tr).sum(),"pontuações",a)
    for k in ("selecionado","p10"):
        frac = (b[k]-b.base)/(b.todos-b.base)
        print(k,(a[k]-a.base)/(a.todos-a.base),np.quantile(frac,[.025,.975]),
              "dif vs 87%",np.quantile(b[k]-b.base-.87*(b.todos-b.base),[.025,.975]))
    print("ganho 46-16", np.quantile(b.todos-b.base,[.025,.975]))


if __name__=="__main__":
    main()
