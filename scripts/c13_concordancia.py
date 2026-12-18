"""Teste suplementar da concordância das escolhas, com 256 novas sementes."""
from c13_selecao import preparar, OUT, C, E, S, D, M, I, B
from c13_calibrar import FAM, NT, carregar, empilhar, parte, ajustar, medir
import numpy as np
import pandas as pd


def desenho(a):
    esc = a["regional_esc"]
    consenso = (esc[:,0]>=0)&(esc==esc[:,:1]).all(1)
    parcial = ~consenso & (esc>=0).any(1)
    reg = (esc>=S.MAPAS).any(1)
    x = a["regional_x"]
    # As duas colunas penúltimas de amplitude somam s*(RMS-.04)/.04.
    s = (esc>=0).mean(1)
    amp = x[:,-3:-1].sum(1)/np.maximum(s,.2)
    col = [a["x"]*(s==0)[:,None]]
    for grupo in (parcial,consenso):
        for espacial in (~reg,reg):
            sel = (grupo&espacial).astype(float)
            col.extend([sel,sel*amp])
    return np.column_stack(col)


def casos(t,r,w):
    x = M.padronizar(r["s"],w)
    for k,d in C.campos(t,r,OUT,46000,256):
        rng = np.random.default_rng(713000+k)
        mu = (1+d.astype(float))*r["e"]
        n0 = rng.poisson(mu)
        u = []
        for _ in d:
            nome = "PSFSIZE_"+rng.choice(list("GRZ"))
            def curva(p):
                z = x[:,r["nomes"].index(p)]
                a = np.tanh(rng.uniform(1,3)*(z-rng.uniform(-.6,.6)))
                return a-w@a
            u.append(M.padronizar(curva("EBV")*curva(nome),w))
        u = np.stack(u)
        for j in (0,1,3,5):
            f = 1+u*j/100
            assert f.min()>0
            n = n0 if j==0 else rng.binomial(n0,np.minimum(f,1))+rng.poisson(mu*np.maximum(f-1,0))
            yield k,j,d,n0,n.astype(float),f


def gerar():
    t,r,q,w,s = C.dados_base(OUT)
    z,nomes,borda = S.dicionario(t,r,w)
    aj,op,cortes = preparar(t,r,q,w,s,z,borda)
    h = C.carregar(C.H5/"largo.npz")
    tr = (r["e"]**2)@B.variancias(t,r)
    pasta = OUT/"extra"
    pasta.mkdir(exist_ok=True)
    for k,j,d,n0,n,f in casos(t,r,w):
        dest = pasta/f"{k}_{j}.npz"
        if dest.exists():
            y0 = C.carregar(dest)["y0"]
            continue
        if not j:
            y0 = I.espectros(r,d,n0,np.ones_like(n0),tr)
        _,x = I.estimar(n,q,w,h,aj)
        esc,beta = [],[]
        for tf,treino,g in op:
            v,b = S.medir(S.escores(n,tf,treino),g)
            esc.append(np.where(v.max(1)>cortes[1],v.argmax(1),-1))
            beta.append(b)
        esc = np.stack(esc)
        p = D.expandir(n,r,q,w,aj,z,borda,esc,np.stack(beta))
        y = y0.copy()
        ind = (np.abs(p-1).max(1)>1.e-10)|(n!=n0).any(1)
        if ind.any():
            y[ind] = I.espectros(r,d[ind],n[ind],p[ind],tr)
        E.gravar(dest,id=k+np.arange(len(d)),regional_y=y,regional_x=S.atributos(x,p,w,esc),
                 regional_esc=esc.T,x=x,y0=y0,rms=np.sqrt((p/f-1)**2@w))
        print(k,j,flush=True)


def avaliar():
    d = carregar()
    treino = empilhar({f:parte(d[f],slice(0,NT)) for f in FAM},FAM)
    tr = dict(treino,regional_x=desenho(treino))
    antigo = ajustar(treino,"regional")
    np.testing.assert_allclose(antigo[0],C.carregar(OUT/"congelado_regional.npz")["coef"])
    novo = ajustar(tr,"regional")
    E.gravar(OUT/"extra_coef.npz",coef=novo[0])
    sigma = d["limpo"]["y0"][:,0].std(ddof=1)
    rows = []
    for j in (0,1,3,5):
        lotes = [C.carregar(OUT/f"extra/{k}_{j}.npz") for k in range(46000,46256,32)]
        a = {k:np.concatenate([v[k] for v in lotes]) for k in lotes[0]}
        assert set(a["id"]).isdisjoint(treino["id"])
        e = a["regional_esc"]
        quieto = (e<0).all(1)&(a["x"][:,:-1].sum(1)==0)
        for nome,fit in (("sem_I",(np.zeros((1,13)),np.zeros((1,1,13)))),("integral",antigo),("consenso",novo)):
            dados = dict(a,regional_x=desenho(a)) if nome=="consenso" else a
            _,v,ep,_,_ = medir(dados,"regional",nome,fit,sigma)
            rows.append(dict(amp=j,metodo=nome,n=len(e),disparos=(e>=0).any(1).sum(),
                             inativos=quieto.sum(),contrib_inativos=(a["regional_y"][quieto,1]-
                             a["y0"][quieto,1]).sum()/a["y0"][:,1].sum(),
                             unanimes=((e[:,0]>=0)&(e==e[:,:1]).all(1)).sum(),rms=a["rms"].mean(),
                             delta=v[0],ep_A=ep[0],auto=v[1],ep_auto=ep[1],cross=v[7],ep_cross=ep[7],
                             max95=np.max(abs(v[[1,7]]-1)+2.241403*ep[[1,7]])))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"concordancia.csv",index=False)
    print(df.round(5).to_string(index=False))


if __name__=="__main__":
    gerar()
    avaliar()
