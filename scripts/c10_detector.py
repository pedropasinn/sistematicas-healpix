"""Base adaptativa em 64. Detecção e estimação somente no treino de cada parte."""
from c10_ambiente import OUT, RAIZ
import numpy as np
import pandas as pd
from src.simtreino import contexto as C, resposta as I, medidas as B
from src.simtreino.entrada import gravar, assinatura
from src.transferencia import detector as D
from src import vazamento as V

C7 = RAIZ/"saidas/c7"
NT,NC = 1536,1280


def montar(t,r,w):
    rng = np.random.default_rng(101042)
    ns,ds = [],[]
    for k,d in C.campos(t,r,C7,30000,1536):
        ns.append(rng.poisson(r["e"]*(1+d.astype(float))).astype(np.int32))
        if k>=30000+NC:
            ds.append(d)
    a = np.vstack(ns)
    limpo = C.carregar(C7/"validacao/limpo.npz")
    dados = dict(reserva=dict(n=a[NC:],f=np.ones(len(w)),d=np.vstack(ds)),limpo=limpo)
    dados["int5"] = I.interacoes(r,limpo,w)["int5"]
    for fam in ("fora","linear","nao_linear","nao_local","degrau","aditiva"):
        dados[fam] = C.carregar(C7/f"validacao/{fam}.npz")
    return a[:NC],dados


def detectar(t,r,q,w,s):
    treino = C.nulos(t,r)
    aj = C.cruzado(r,q,treino,s,5)
    cal,dados = montar(t,r,w)
    n = np.vstack([treino[:NT],cal,*[a["n"] for a in dados.values()]]).astype(np.float32)
    del treino
    z, nomes, borda = D.candidatos(r,w)
    beta,qui = [],[]
    chave = assinatura(n,q,z)
    for j,(_,d,_) in enumerate(aj):
        arq = OUT/f"detector_{j}.npz"
        if not arq.exists():
            est,coef = D.medir(n,z,borda,d,r["e"],NT)
            gravar(arq,est=est,coef=coef,chave=chave)
        a = C.carregar(arq)
        assert str(a["chave"])==chave
        beta.append(a["coef"][NT+NC:])
        qui.append(a["est"])
        print("Detector na parte",j,flush=True)
    beta,qui = np.stack(beta),np.stack(qui)
    ne = n[NT+NC:].astype(float)
    del n
    pred = {}
    for nome,ng in (("mapas",136),("espacial",168)):
        corte,escolha = D.decisao(qui,NT,NC,ng)
        print(nome,"corte",corte,"nulos acionados na calibração",
              (escolha[:,NT:NT+NC]>=0).any(0).sum(),flush=True)
        esc = escolha[:,NT+NC:]
        p = D.expandir(ne,r,q,w,aj,z,borda,esc,beta)
        pred[nome] = dict(p=p,esc=esc)
    h = C.carregar(C.H5/"largo.npz")
    p,c = I.estimar(ne,q,w,h,aj)
    pred["cf5"] = dict(p=p,esc=np.full((5,len(ne)),-1))
    # A origem e os pesos da calibração são fixos antes de abrir o detector.
    coef = C.carregar(C7/"cf5_I.npz")["coef"]
    return pred, dados, c@coef, nomes, qui[:,NT+NC:]


def avaliar(t,r,q,w,pred,dados,ajuste,nomes,qui):
    tr = r["e"]**2@B.variancias(t,r)
    ref = np.array([B.amplitude(x,r["e"],1.,tr) for x in dados["limpo"]["n"]])
    sigma = ref.std(ddof=1)
    linhas, stats, selecao = [],[],[]
    inicio = 0
    for fam,a in dados.items():
        n = a["n"].astype(float)
        ix = slice(inicio,inicio+len(n))
        f = np.broadcast_to(a["f"],n.shape)
        zero = n if fam=="reserva" else dados["limpo"]["n"]
        d = a["d"] if fam in ("reserva","limpo") else dados["limpo"]["d"]
        bruto = np.array([B.amplitude(x,r["e"],1.,tr) for x in zero])
        for nome,v in pred.items():
            p = v["p"][ix]
            esc = v["esc"][:,ix]
            np.testing.assert_allclose(p@w,1.,atol=1.e-9)
            if nome!="cf5":
                sem = (esc<0).all(axis=0)
                np.testing.assert_allclose(p[sem],pred["cf5"]["p"][ix][sem],atol=1.e-9)
            y = np.array([B.amplitude(x,r["e"],b,tr) for x,b in zip(n,p)])
            var = (y-bruto)/sigma
            corr = var-ajuste[ix,0]/sigma
            erro = np.sqrt((p/f-1)**2@w)
            acionou = (esc>=0).any(axis=0)
            linha = dict(familia=fam,metodo=nome,n=len(n),disparos=acionou.sum(),
                         frac_dobras=(esc>=0).mean(),rms=erro.mean(),ep_rms=erro.std(ddof=1)/np.sqrt(len(n)),
                         antes=var.mean(),depois=corr.mean(),ep=corr.std(ddof=1)/np.sqrt(len(n)),
                         vies=(y.mean()-1-ajuste[ix,0].mean())/sigma)
            for i in range(len(n)):
                linhas.append(dict(i=i,familia=fam,metodo=nome,rms=erro[i],disparo=acionou[i],
                                    A=y[i],delta=var[i],delta_I=corr[i],limpo=bruto[i]))
                for k,l in enumerate(esc[:,i]):
                    if l>=0:
                        selecao.append(dict(i=i,familia=fam,metodo=nome,parte=k,grupo=nomes[l],
                                            score=qui[k,inicio+i,l]))
            stats.append(linha)
        if fam in ("reserva","limpo","int5","fora"):
            # Reusar as transformadas idênticas dos céus sem alteração.
            cls = {k:[] for k in ("bruto",*pred)}
            for i,x in enumerate(n):
                _,medir = B.espectros(r,V.contraste(d[i].astype(float),r["fpix"]))
                lim = np.array(medir(zero[i],np.ones(len(w))))
                cls["bruto"].append(lim)
                p0 = pred["cf5"]["p"][inicio+i]
                inicial = lim if np.array_equal(x,zero[i]) and np.allclose(p0,1.,atol=1.e-12,rtol=0) else np.array(medir(x,p0))
                for nome,v in pred.items():
                    p = v["p"][inicio+i]
                    valor = inicial if np.allclose(p,p0,atol=1.e-12,rtol=0) else np.array(medir(x,p))
                    cls[nome].append(valor)
            for linha in stats[-len(pred):]:
                y = np.array(cls[linha["metodo"]])
                yc = y/(1+ajuste[ix,1:].reshape(y.shape))
                for j,k in enumerate(("auto","cross")):
                    for b in (0,4):
                        for label,z in (("H",y),("I",yc)):
                            raz,ep = V.razao_medias(z[:,j,b],np.array(cls["bruto"])[:,j,b])
                            tag = f"{k}_{V.BORDAS[b]}_{label}"
                            linha[tag],linha["ep_"+tag] = raz,ep
        inicio += len(n)
        print(fam,flush=True)
    for nome,v in (("detector",stats),("detector_ceus",linhas),("selecoes",selecao)):
        pd.DataFrame(v).to_csv(OUT/(nome+".csv"),index=False)
    print(pd.DataFrame(stats).iloc[:,:11].round(5).to_string(index=False))


if __name__=="__main__":
    t,r,q,w,s = C.dados_base(OUT)
    avaliar(t,r,q,w,*detectar(t,r,q,w,s))
