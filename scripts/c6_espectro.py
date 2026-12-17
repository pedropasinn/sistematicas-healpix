"""Máscara dependente do seeing e propagação para A e f_NL efetivos."""
import json
import numpy as np
import pandas as pd
import healpy as hp
from src.seeing import ler, OUT, V
from src.seeing.espectro import distribuicoes, mascaras, png, espectros, fisher, P


def main():
    t = ler()
    z,q,area,frac,modelos = distribuicoes(t)
    print("mistura em pp",100*(frac[0,4]-frac[0,0]),100*P.ep_jack(frac[1:,4]-frac[1:,0]),flush=True)
    np.savez_compressed(OUT/"janelas.npz",z=z,area=area,fraca=frac,**modelos)
    cl = t["cl"]
    ell = np.arange(len(cl))
    conf = json.loads((V.MOCKS/"meta.json").read_text())["config"]
    kernel = P.kernel_limber(z,ell)
    deriv = png(conf["z_medio"],len(cl)-1)
    pares,M = mascaras(t,q)
    print("acoplamento",M.shape,flush=True)
    base = M.sum(0)@cl
    resp = M.sum(0)@(cl*deriv)
    lo = np.arange(len(base))
    f = t["fpix"][t["m"]]
    fs = (f@f)**2/(f**4).sum()/hp.nside2npix(256)
    ruido = hp.nside2pixarea(256)/conf["nbar_por_pixel"]*f.sum()/(f@f)
    np.savez_compressed(OUT/"mascaras.npz",M=M,pares=pares,cl=cl,deriv=deriv,kernel=kernel,
                        ruido=ruido,fs=fs)
    espectro = pd.DataFrame(dict(ell=lo,base=base,resp_fnl=resp,ruido=ruido))
    linhas = []
    for nome,h in modelos.items():
        B = espectros(h,area,kernel,pares)
        delta = (B*cl).reshape(len(h),-1)@M.transpose(0,2,1).reshape(-1,len(base))
        # Matriz de covariância para marginalizar a incerteza de forma.
        cov = np.cov(delta[1:],rowvar=False,ddof=0)*(len(h)-2)
        np.savez_compressed(OUT/f"termo_{nome}.npz",ell=lo,delta=delta[0],cov=cov,
                            B=B[0],pares=pares,base=base,replicas=delta[1:])
        espectro[nome] = delta[0]
        espectro[nome+"_ep"] = np.sqrt(cov.diagonal())
        for a,b in [(2,30),(5,30),(10,30),(2,95),(2,200)]:
            ajustes,erro = fisher(lo,base,resp,delta,ruido,fs,a,b)
            linha = dict(modelo=nome,lmin=a,lmax=b)
            for k,v,e in zip(("A_fixo","A","fnl"),ajustes.T,erro):
                linha.update({k:v[0],"ep_"+k:P.ep_jack(v[1:]),"sigma_"+k:e})
            linhas.append(linha)
        print(nome,linhas[-2],flush=True)
    espectro.to_csv(OUT/"termos.csv",index=False)
    pd.DataFrame(linhas).to_csv(OUT/"deslocamento.csv",index=False)


if __name__=="__main__":
    main()
