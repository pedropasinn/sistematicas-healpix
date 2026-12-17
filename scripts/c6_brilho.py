"""Alternativa de duas classes com Z_SPEC direto e calibração regional fixa."""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from src.seeing import OUT, ler, V
from src.seeing.injecao import amostra
from src.seeing.espectro import P, espectros, fisher


def main():
    t=ler()
    c,sel,idx,fraca,_=amostra(t)
    spec=c["spec"][sel]
    ok=(spec>0)&(spec<1.48)&~c["treino"][sel]
    with np.load(OUT/"janelas.npz") as j:
        z,area,frac = j["z"],j["area"],j["fraca"]
    with np.load(OUT/"mascaras.npz") as j:
        kernel,cl,M,pares,resp,ruido,fs=(j[k] for k in ("kernel","cl","M","pares","deriv","ruido","fs"))
    with np.load(OUT/"resposta.npz") as j:
        T,F = j["T"],j["F"]
    # Recalcular P(z|brilho) em cada exclusão, inclusive a amostragem de espectros.
    pais = np.unique(t["pai"][t["m"]],return_inverse=True)[1][idx]
    b = np.searchsorted((z[1:]+z[:-1])/2,spec[ok])
    k = (pais[ok]*2+fraca[ok])*len(z)+b
    y = np.bincount(k,minlength=(pais.max()+1)*2*len(z)).reshape(-1,2,len(z))
    h = np.concatenate((y.sum(0,keepdims=True),P.excluir(y)),axis=0)
    target = np.genfromtxt(P.NZ,names=True)["bin_1_south"]
    target /= target.sum()
    w = frac@area
    w = np.column_stack([1-w,w])[:,:,None]
    print("Espectros por classe",h[0].sum(1))
    a = gaussian_filter1d(h.astype(float),.7,axis=-1)+.01
    for _ in range(500):
        a *= np.divide(target,a.sum(1,keepdims=True),out=np.zeros_like(a[:,:1]),where=target>0)
        a *= w/a.sum(2,keepdims=True)
        if np.max(abs(a.sum(1)-target))<1e-11:
            break
    pop = a/w
    just = pop[:,0,None,:]*(1-frac[:,:,None])+pop[:,1,None,:]*frac[:,:,None]
    assert np.max(abs(np.einsum("q,bqz->bz",area,just)-target))<1e-9
    B = espectros(just,area,kernel,pares)
    proj = B.reshape(len(B),-1)@T.reshape(2,-1).T
    pix = np.c_[proj[:,0]/F[0,0],proj@np.linalg.inv(F)]
    delta = (B*cl).reshape(len(B),-1)@M.transpose(0,2,1).reshape(-1,M.shape[1])
    base = M.sum(0)@cl
    resp = M.sum(0)@(cl*resp)
    ps,_ = fisher(np.arange(len(base)),base,resp,delta,ruido,fs,2,30)
    cov = np.cov(delta[1:],rowvar=False,ddof=0)*(len(delta)-2)
    np.savez_compressed(OUT/"termo_espectros.npz",base=base,delta=delta[0],cov=cov,B=B[0],
                        pares=pares,replicas=delta[1:],ell=np.arange(len(base)),pop=pop[0])
    res=[]
    for metodo,v in [("pixel",pix),("pseudo_2_30",ps)]:
        linha=dict(metodo=metodo)
        for k,x in zip(("A_fixo","A","fnl"),v.T):
            linha.update({k:x[0],"ep_"+k:P.ep_jack(x[1:])})
        res.append(linha)
    print(res)
    pd.DataFrame(res).to_csv(OUT/"brilho.csv",index=False)


if __name__=="__main__":
    main()
