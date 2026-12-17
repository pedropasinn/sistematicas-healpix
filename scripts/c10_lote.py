"""Funções de transferência em NSIDE 256. Repetir após a chegada de JSONs."""
from c10_ambiente import OUT, RAIZ
import hashlib
import json

import numpy as np
import pandas as pd

from src import dados
from src.transferencia import lote as L, resposta as R

NB = 3000
B = L.B
FAM = L.FAM


def reais():
    t = dados.carregar_tabela()
    real = {}
    bruto = L.potencia(t,t["n"])
    pd.DataFrame(dict(ell=B[:-1],cl=bruto)).to_csv(OUT/"sem_peso.csv",index=False)
    for geo,folder in zip(L.GEO,("referencias","referencias_blocos_8")):
        pasta = RAIZ/"saidas"/folder
        prev = json.loads((pasta/"resumo.json").read_text())
        np.testing.assert_allclose(bruto,prev["sem_peso"]["cl"],rtol=1.e-7)
        for m in L.MET:
            for label,arq in (("salvo",pasta/f"F_{m}.npy"),("lote",OUT/f"F_{m}_{geo}.npy")):
                if not arq.exists():
                    if label=="salvo":
                        raise FileNotFoundError(arq)
                    continue
                f = np.load(arq)
                assert f.shape==t["n"].shape and (f>0).all()
                v = L.potencia(t,t["n"],f)
                if label=="salvo" and m in prev:
                    np.testing.assert_allclose(v,prev[m]["cl"],rtol=1.e-7)
                real[m,geo,label] = v
    return real


def executar():
    reg,origem,estat = L.ler()
    print("Registros",len(reg),estat,flush=True)
    real = reais()
    amostras = {}
    manifesto = []
    for m,g,f,i in sorted(reg):
        manifesto.append(dict(metodo=m,geom=g,familia=f,i=i,cal=i in L.CAL,
                               arquivo=origem[m,g,f,i],sha=hashlib.sha256(reg[m,g,f,i].tobytes()).hexdigest()))
    pd.DataFrame(manifesto).to_csv(OUT/"manifesto.csv",index=False)
    for m in L.MET:
        for geo in L.GEO:
            for f in FAM:
                for cal in (True,False):
                    idx = np.array([i for i in L.SEMENTES if (m,geo,f,i) in reg and (i in L.CAL)==cal])
                    a = np.stack([reg[m,geo,f,i] for i in idx])
                    amostras[m,geo,f,cal] = idx,a[:,0],a[:,1],a[:,2]
    # Reamostrar a união preserva o mesmo multiplicador para cada ocorrência do céu.
    rng = np.random.default_rng(100011)
    cont = np.zeros((NB+100,160))
    for ids in (L.CAL,np.setdiff1d(L.SEMENTES,L.CAL)):
        cont[:,ids-50] = rng.multinomial(80,np.full(80,1/80),len(cont))
    valid = np.ones(len(cont),bool)
    for ids,*_ in amostras.values():
        valid &= (cont[:,ids-50]>0).sum(1)>=3
    cont = np.vstack([np.ones(160),cont[valid][:NB]])
    print("Réplicas válidas",len(cont)-1,flush=True)
    ids,x,_,_ = amostras["linear",L.GEO[0],"limpo",True]
    w = R.pesos(cont,ids-50)
    xl = x[:,:4].mean(1)
    sig = np.sqrt((w@xl**2-(w@xl)**2)*80/79)
    print("sigma_ref",sig[0], flush=True)
    curvas, matriz, teste, pontos, espectros, transporte, placar = ([] for _ in range(7))
    erros = {}
    for m in L.MET:
        for geo in L.GEO:
            chancela = dict(metodo=m,geom=geo)
            for origem_f in FAM:
                ids,x,y,o = amostras[m,geo,origem_f,True]
                ncal = len(ids)
                wc = R.pesos(cont,ids-50)
                chave = dict(**chancela,calibrador=origem_f,ncal=ncal)
                fit = R.ajustar(x,y,wc)
                diag,mat,b,inv,sv = fit
                resultados = [("R",diag),("oraculo",(wc@o)/(wc@x)),("offset",b)]
                for tipo,z in resultados:
                    for j,l in enumerate(B[:-1]):
                        curvas.append(dict(**chave,tipo=tipo,ell=l,**R.sumario(z[:,j])))
                # Escore no campo gaussiano inicial, sem derivar o gerador de contagens.
                score = np.stack([np.load(OUT/f"escores/{i}.npz")["score"] for i in ids])
                def resposta_score(v):
                    return R.cov(wc,v,score)*ncal/(ncal-1)/(wc@x)[:,:,None]
                for tipo,z in (("afim",mat), ("escore",resposta_score(y)),
                               ("escore_limpo",resposta_score(x)), ("escore_diferenca",resposta_score(y-x))):
                    ep = z[1:].std(0,ddof=1)
                    lo,hi = np.quantile(z[1:],[.025,.975],axis=0)
                    for j,l in enumerate(B[:-1]):
                        for k,h in enumerate(B[:-1]):
                            matriz.append(dict(**chave,tipo=tipo,saida=l,entrada=h,
                                               valor=z[0,j,k],ep=ep[j,k],inf=lo[j,k],sup=hi[j,k]))
                for label in ("salvo","lote"):
                    if (m,geo,label) not in real:
                        continue
                    vals = real[m,geo,label]
                    for modo in ("bruto","diagonal","afim"):
                        calc = R.recuperar(vals[None,:],fit,modo)[:,0]
                        for l,v in zip([0,*B[:-1]], [calc[:,:4].mean(1), *calc.T]):
                            espectros.append(dict(**chave,fonte=label,modo=modo,ell=l,**R.sumario(v)))
                desvios = {}
                for f in FAM:
                    it,xt,yt,ot = amostras[m,geo,f,False]
                    wt = R.pesos(cont,it-50)
                    chave2 = dict(**chave,familia=f,nteste=len(it))
                    alvo = xt[:,:4].mean(1)
                    for modo in ("diagonal","afim","bruto"):
                        calc = R.recuperar(yt,fit,modo)
                        z = calc[:,:,:4].mean(2)
                        err = z-alvo
                        vi = (err*wt).sum(1)/sig
                        raz = (z*wt).sum(1)/(wt@alvo)
                        transporte.append(dict(**chave2,modo=modo,razao=raz[0],ep_razao=raz[1:].std(ddof=1),
                                                **R.sumario(vi)))
                        if origem_f!="limpo":
                            continue
                        desvios.setdefault(modo,[]).append(vi)
                        for j,i in enumerate(it):
                            pontos.append(dict(**chave2,modo=modo,i=i,corrigido=z[0,j],
                                               limpo=alvo[j],oraculo=ot[j,:4].mean()))
                        resid = calc[0]-xt
                        for j,l in enumerate(B[:-1]):
                            ratio = (calc[:,:,j]*wt).sum(1)/(wt@xt[:,j])
                            teste.append(dict(**chave2,modo=modo,ell=l,
                                              rms=np.mean(resid[:,j]**2)**.5,**R.sumario(ratio)))
                        eq = (wt*(err/sig[:,None])**2).sum(1)
                        if m=="linear":
                            erros[geo,f,modo] = (it,err)
                        orig,comparar = erros[geo,f,modo]
                        eqref = (wt*(comparar[:,np.searchsorted(orig,it)]/sig[:,None])**2).sum(1)
                        ratio = eq/eqref
                        placar.append(dict(**chave2,modo=modo,delta=vi[0],ep=vi[1:].std(ddof=1),
                                           razao=raz[0],ep_razao=raz[1:].std(ddof=1),
                                           sd=z[0].std(ddof=1)/sig[0],eqm=eq[0],
                                           eqm_linear=ratio[0],sup_eqm_linear=np.quantile(ratio[1:],.95),
                                           svmin=sv[0],inv_limitada=(sv[1:]<.10).mean()))
                for modo,vet in desvios.items():
                    v = np.stack(vet,axis=1)
                    # Faixa simultânea para as três famílias, por máximo centrado.
                    meia = np.quantile(np.max(abs(v[1:]-v[0]),axis=1),.95)
                    for row in placar:
                        if row["metodo"]==m and row["geom"]==geo and row["modo"]==modo:
                            row.update(limite95=abs(row["delta"])+meia,
                                       max_abs=np.max(abs(v[0])),max95=np.max(abs(v[0]))+meia)
            print(m,geo,"ok",flush=True)
    for name,rows in (("curvas",curvas),("matriz",matriz),("teste_bandas",teste),("teste_ceus",pontos),
                      ("reais",espectros),("transporte",transporte),("placar_pesos",placar)):
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)


if __name__=="__main__":
    executar()
