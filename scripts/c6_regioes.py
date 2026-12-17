"""Efeitos lineares por região. Comparação pura e com uma segunda origem."""
import numpy as np
import pandas as pd
from src.seeing import ler, OUT, V, logscore
from src import exposicao_feats as E
from src.espectro import pseudo_cl, sobredensidade, ruido_poisson

REG = ["norte","decals","des"]
PRIORS = {"comum":0., "estreito":.003, "hier":.01, "largo":.03, "separado":np.inf}


def previsoes(x,f,y,reg,tr,te):
    """Perfil da média separado por origem. Desvios por região com N(0,tau²)."""
    p = x.shape[1]
    sd = x[tr].std(0)
    if p>16:
        # Os zeros do Norte indicam ausência de cobertura e não entram na escala.
        sd[16:] = x[tr & (reg!="norte"),16:].std(0)
    sd[sd==0]=1
    regs = sorted(set(reg[tr]))
    est = {}
    for k in regs:
        m = tr & (reg==k)
        mu = np.average(x[m],axis=0,weights=f[m])
        v = (x[m]-mu)/sd
        barra = y[m].sum(axis=0)/f[m].sum()
        # Curvatura condicional a 4,31 objetos por pixel.
        est[k] = (4.31*(v.T*f[m])@v,4.31*(v.T@y[m])/barra,mu)
    alvo = reg[te][0]
    assert (reg[te]==alvo).all()
    centro = est[alvo][2] if alvo in regs else (
        est[regs[0]][2] if len(regs)==1 else np.average(x[te],axis=0,weights=f[te]))
    teste = (x[te]-centro)/sd
    for nome,tau in PRIORS.items():
        if nome=="separado" and alvo not in regs:
            continue
        if nome=="separado":
            h,g,_ = est[alvo]
            coef = np.linalg.solve(h+np.eye(p)/.05**2,g)
        elif not tau:
            coef = np.linalg.solve(sum(h for h,g,_ in est.values())+np.eye(p)/.05**2,
                                   sum(g for h,g,_ in est.values()))
        else:
            H = np.diag(np.repeat([.05**-2]+[tau**-2]*len(regs),p))
            G = np.zeros((len(H),y.shape[1]))
            for j,k in enumerate(regs,1):
                h,g,_ = est[k]
                ix = np.r_[0:p,j*p:(j+1)*p]
                H[np.ix_(ix,ix)] += np.tile(h,(2,2))
                G[ix] += np.tile(g,(2,1))
            b = np.linalg.solve(H,G).reshape(-1,p,y.shape[1])
            coef = b[0]+b[1+regs.index(alvo)] if alvo in regs else b[0]
        yield nome, np.maximum(1+teste@coef,.05),coef[:,0]
    if len(regs)==1:
        h,g,_ = est[regs[0]]
        coef = np.linalg.lstsq(h,g,rcond=1e-12)[0]
        yield "sem_prior",np.maximum(1+teste@coef,.05),coef[:,0]


def medir(t, m, y, pred, info, bins, bruto):
    f,h,n = t["fpix"][m],t["hpix"][m],y[m]
    pred /= np.average(pred,axis=0,weights=f)
    w = 1/pred
    s = logscore(np.log(pred[:,0:1]),n[:,0],f)[:,0]
    pai = t["pai"][m]
    j = np.unique(pai,return_inverse=True)[1]
    b = np.bincount(j,s)
    a = np.bincount(j,f)
    leave = (s.sum()-b)/(f.sum()-a)*f.sum()
    chi = np.array([v for _,v in E.chi_mapas(n[:,0],f,w[:,0],bins)])
    def cl(q):
        res = []
        for u,v in zip(n[:,1:].T,q[:,1:].T):
            c = pseudo_cl(256,h,sobredensidade(u,f,v),f,lmax=12)-ruido_poisson(u,f,256,v)
            res.append(c[2:10].mean())
        return np.array(res)
    v = cl(w)
    if info["destino"] not in bruto:
        bruto[info["destino"]] = cl(np.ones_like(w))
    ref = bruto[info["destino"]]
    perda = 1-v.mean()/ref.mean()
    return dict(**info,ganho=s.sum(),ep=np.sqrt(len(b)-1)*leave.std(),
                base=chi[:16].sum(),extras=chi[16:].sum() if len(chi)>16 else np.nan,
                perda=perda,ep_perda=np.std(v-(1-perda)*ref,ddof=1)/np.sqrt(len(v))/ref.mean(),
                minimo=pred[:,0].min(),maximo=pred[:,0].max()), b,a


def main():
    t = ler()
    m,reg,f = t["m"],t["regiao"],t["fpix"]
    valid = m|(reg=="norte")
    d = V.dobras(t,8)
    d[m] = t["d"]
    # Mesmo identificador para pais que cruzam a fronteira Norte/Sul.
    for pai in np.intersect1d(t["pai"][m],t["pai"][reg=="norte"]):
        ix = t["pai"]==pai
        d[ix] = d[m&ix][0]
    x = np.zeros((len(f),46))
    x[:,:16] = t["s"]
    x[m,16:] = t["x"][:,16:]
    ys=[t["n"]]
    for i in range(10):
        with np.load(V.MOCKS/f"mock_{i:04d}.npz") as g:
            ys.append(g["n_limpo"])
    y = np.column_stack(ys)
    linhas,coefs,bruto = [],[],{}
    for alvo in REG:
        te = valid&(reg==alvo)
        bins = E.grupos(x[te,:16 if alvo=="norte" else 46],f[te])
        for modo in (["blocos","duas"] if alvo=="norte" else ["direta","duas","blocos"]):
            for p in ([16] if alvo=="norte" else [16,18,46]):
                col = list(range(p)) if p!=18 else list(range(16))+[t["atributos"].index(k) for k in ("seeing_q10_r","seeing_q10_z")]
                pred = {}
                base = dict(destino=alvo,modo=modo,p=p)
                for j in (range(5) if modo=="blocos" else [-1]):
                    if modo=="blocos":
                        tr = valid & (d!=j) & (d!=(j+1)%5)
                        test = te & (d==j)
                        assert not np.intersect1d(t["pai"][tr],t["pai"][test]).size
                    else:
                        tr = valid & ~te & (d!=0)
                        if modo=="direta":
                            tr &= m
                        test = te
                    for k,v,c in previsoes(x[:,col],f,y,reg,tr,test):
                        if k not in pred:
                            pred[k]=np.full((te.sum(),y.shape[1]),np.nan)
                        pred[k][test[te]] = v
                        coefs.extend(dict(**base,prior=k,dobra=j,mapa=t["atributos"][l],beta=b)
                                     for l,b in zip(col,c))
                blocos = {}
                for k,v in pred.items():
                    assert np.isfinite(v).all()
                    row,b,a = medir(t,te,y,v,dict(**base,prior=k),bins,bruto)
                    blocos[k]=b
                    delta = b-blocos["comum"]
                    row["dif_comum"] = delta.sum()
                    row["ep_dif"] = np.sqrt(len(b)-1)*np.std((delta.sum()-delta)/(a.sum()-a))*a.sum()
                    linhas.append(row)
                print(base,flush=True)
                pd.DataFrame(linhas).to_csv(OUT/"regioes.csv",index=False)
    pd.DataFrame(coefs).to_csv(OUT/"coeficientes.csv",index=False)


if __name__=="__main__":
    main()
