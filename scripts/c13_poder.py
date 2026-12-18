"""Planejamento para a régua conjunta de C10. Piloto pareado, não certificação."""
from c13_ambiente import OUT
import numpy as np
import pandas as pd
from src.transferencia import lote as L

def influencia(x,y,cal,teste):
    # x (céus, bandas), y (céus, família, banda)
    xc, yc = x[cal], y[cal,0]
    xt, yt = x[teste],y[teste]
    mx,my = xc.mean(0),yc.mean(0)
    r = my/mx
    sig = xc.mean(1).std(ddof=1)
    z = (yt/r-xt[:,None,:]).mean(2)/sig
    mu = z.mean(0)
    dt = z-mu
    dlog = yc/my-xc/mx
    ds = ((xc.mean(1)-xc.mean())**2/xc.mean(1).var()-1)/2
    dc = -dlog@(yt.mean(0)/r).T/len(r)/sig-ds[:,None]*mu
    return mu,dc,dt


def sim(cov,rng):
    return rng.multivariate_normal(np.zeros(3),cov,120000)


def decisao(mu,z,modo):
    # max |mu + Z/sqrt(n)| +/- h/sqrt(n)
    h = np.quantile(abs(z).max(1),.95)
    n0 = int(np.ceil((h/abs(.2-abs(mu).max()))**2))
    def p(n):
        m = abs(mu*np.sqrt(n)+z).max(1)
        return np.mean(m+h < .2*np.sqrt(n)) if modo=="aceitar" else np.mean(m-h>.2*np.sqrt(n))
    def nmin(alvo):
        lo,hi = 0,10_000_000
        while hi-lo>1:
            n = (lo+hi)//2
            if p(n)>=alvo:
                hi = n
            else:
                lo = n
        return hi
    return dict(h=h,n_central=n0,n80=nmin(.8),n90=nmin(.9),p160=p(160),p512=p(512),
                p1024=p(1024),p2048=p(2048))


def executar():
    dados,_,_ = L.ler()
    rows,infos = [],[]
    rng = np.random.default_rng(130104)
    c = np.isin(L.SEMENTES,L.CAL)
    todos = np.ones(160,bool)
    for g in L.GEO:
        a = np.array([[dados["quadratica",g,f,i] for f in L.FAM] for i in L.SEMENTES])
        x,y = a[:,0,0,:4],a[:,:,1,:4]
        mu,dc,dt = influencia(x,y,c,~c)
        rev = influencia(x,y,~c,c)[0]
        full,ac,at = influencia(x,y,todos,todos)
        for j,f in enumerate(L.FAM):
            infos.append(dict(geom=g,familia=f,original=mu[j],invertido=rev[j],media_cf=(mu[j]+rev[j])/2,
                              piloto=full[j],ep_cal=dc[:,j].std(ddof=1)/np.sqrt(80),
                              ep_teste=dt[:,j].std(ddof=1)/np.sqrt(80),
                              ep_piloto=(ac+at)[:,j].std(ddof=1)/np.sqrt(160)))
        cov = lambda x: np.cov(x.T)
        piso = np.quantile(abs(sim(cov(dc),rng)).max(1),.95)/np.sqrt(80)
        print(g,"piso 80 cal.",piso,flush=True)
        for plano,mat in (("original",cov(dc)+cov(dt)),("piloto",cov(ac)+cov(at)),
                          ("cruzado",cov(ac+at)),("R_conhecido",cov(dt))):
            z = sim(mat,rng)
            for nome,u in [("centro_C10",mu),("populacao",full),("falha_030",np.array([0.,.30,0.]))]:
                if plano=="cruzado" and nome=="centro_C10":
                    continue
                modo = "aceitar" if abs(u).max()<.2 else "refutar"
                rows.append(dict(geom=g,plano=plano,cenario=nome,decisao=modo,piso=piso,
                                 **decisao(u,z,modo)))
    a,b = pd.DataFrame(rows),pd.DataFrame(infos)
    a.to_csv(OUT/"poder.csv",index=False)
    b.to_csv(OUT/"piloto.csv",index=False)
    print(b.round(5).to_string(index=False))
    print(a.round(4).to_string(index=False))

def atualizar():
    paths = [OUT/f"quadratica/q_{i:05d}.npz" for i in range(210,1490)]
    if not all(p.exists() for p in paths):
        return
    xs,ys = [],[]
    for i,p in enumerate(paths,210):
        with np.load(p) as a:
            assert int(a["i"])==i and tuple(a["familias"])==L.FAM
            xs.append(a["x"][:4])
            ys.append(a["y"][:,:4])
    mu,dc,dt = influencia(np.stack(xs),np.stack(ys),slice(None),slice(None))
    mat = np.cov(dc.T)+np.cov(dt.T)
    z = sim(mat,np.random.default_rng(130116))
    orig = pd.read_csv(OUT/"transporte_novo.csv").delta.to_numpy()
    rows = []
    for nome,v in (("medias",mu),("simetrico",orig)):
        rows.append(dict(centro=nome,nao_linear=v[1],**decisao(v,z,"aceitar")))
    a = pd.DataFrame(rows)
    print(a.to_string(index=False))
    a.to_csv(OUT/"poder_atualizado.csv",index=False)


if __name__=="__main__":
    executar()
    atualizar()
