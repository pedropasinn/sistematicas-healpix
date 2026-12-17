"""A mesma interação em cinco campos. Troca dos pesos apenas dentro de uma função."""
from c10_detector import C, I, B, D, C7, OUT, NT, NC, montar
import numpy as np
import pandas as pd


def experimento():
    t,r,q,w,s = C.dados_base(OUT)
    treino = C.nulos(t,r)
    aj = C.cruzado(r,q,treino,s,5)
    tr = (r["e"]**2)@B.variancias(t,r)
    _,dados = montar(t,r,w)
    limpo = dados["limpo"]["n"]
    ref = np.array([B.amplitude(x,r["e"],1.,tr) for x in limpo])
    sigma = ref.std(ddof=1)
    d = dados["reserva"]["d"][:200].astype(float)
    n0 = dados["reserva"]["n"][:200]
    rng = np.random.default_rng(101045)
    blocos = []
    for fam in ("limpo","int5","fora"):
        f = np.broadcast_to(dados[fam]["f"],(50,len(w)))
        f = np.tile(f,(4,1))
        n = rng.binomial(n0.astype(int),np.minimum(f,1.))
        n += rng.poisson(r["e"]*(1+d)*np.maximum(f-1.,0.))
        blocos.append(np.vstack([dados[fam]["n"],n]))
    n = np.vstack(blocos).astype(float)
    z,nomes,borda = D.candidatos(r,w)
    beta,qui,anterior = [],[],[]
    for j,(_,dual,_) in enumerate(aj):
        ant = C.carregar(OUT/f"detector_{j}.npz")
        anterior.append(ant["est"])
        est,b = D.medir(np.vstack([treino[:NT],n]).astype(np.float32),z,borda,dual,r["e"],NT)
        qui.append(est[NT:])
        beta.append(b[NT:])
    beta,qui = np.stack(beta),np.stack(qui)
    pred = {"cf5":C.aplicar(n,q,w,aj)[0]}
    for metodo,ng in (("mapas",136),("espacial",168)):
        corte,_ = D.decisao(np.stack(anterior),NT,NC,ng)
        g = qui[:,:,:ng]
        esc = np.where(g.max(2)>corte,g.argmax(2),-1)
        pred[metodo] = D.expandir(n,r,q,w,aj,z,borda,esc,beta)
    linhas = []
    for k,fam in enumerate(("limpo","int5","fora")):
        for i in range(50):
            idx = k*250+i+np.arange(5)*50
            x = n[idx]
            for nome,p in pred.items():
                u = 1/p[idx]
                a = ((x*(x-1))@(u*u).T-2*(r["e"]*x)@u.T+r["e"]@r["e"])/tr
                proprio = np.trace(a)/5
                outro = (a.sum()-np.trace(a))/20
                linhas.append(dict(familia=fam,metodo=nome,i=i,A=a[0,0],proprio=proprio,outro=outro,
                                   diferenca=(proprio-outro)/sigma))
    df = pd.DataFrame(linhas)
    orig = pd.read_csv(OUT/"detector_ceus.csv")
    conf = df.merge(orig,on=["familia","metodo","i"])
    assert len(conf)==450
    np.testing.assert_allclose(conf.A_x,conf.A_y,atol=1.e-8)
    df.to_csv(OUT/"troca.csv",index=False)
    print(df.groupby(["familia","metodo"]).diferenca.agg(["mean","sem"]).to_string())


if __name__=="__main__":
    experimento()
