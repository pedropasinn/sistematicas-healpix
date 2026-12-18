"""Mede treino e partes independentes. Retomada por bloco completo."""
import argparse
import json
import time
import numpy as np
from src.fnl import CAL
from src.fnl.rodada12 import EXTRA,contagens
from src.fnl.rodada14 import OUT,P,C9,C12,geometria
from src.fnl.medidas14 import Medidas,somar


def treino(m,t):
    def preparar(n):
        return np.stack([somar(y,t["j64"]) for y in n])
    cal=[]
    extra=[]
    for start in range(0,len(CAL),8):
        a=np.concatenate([np.load(C9/f"ceus_v2/{i}.npy",mmap_mode="r")[:,0] for i in CAL[start:start+8]])
        cal.append(m.medir(preparar(a)))
    for start in range(0,len(EXTRA),24):
        extra.append(m.medir(preparar(contagens(EXTRA[start:start+24]))))
    x=np.concatenate(cal).reshape(len(CAL),3,len(P["mapas"]),7,10)
    y=np.concatenate(extra)
    for k in ["p18","prof","mista"]:
        i=P["mapas"].index(k)
        with np.load(C12/"espectros_cal.npz") as z:
            np.testing.assert_allclose(x[:,:,i],z[k],atol=1.e-14,rtol=1.e-8)
        with np.load(C12/"espectros_novos.npz") as z:
            np.testing.assert_allclose(y[:,i],z[k][:len(EXTRA),0],atol=1.e-14,rtol=1.e-8)
    np.savez(OUT/"treino.npz",cal=x,extra=y,shot=np.stack(list(m.shot.values())))
    print("treino",x.shape,y.shape,flush=True)


def bloco(m,parte,aguardar):
    path=OUT/f"bandas/{parte:02}.npz"
    if path.exists():
        return
    sementes=[P["inicio"]+k*P["passo_seed"]+i for k in range(6)
              for i in range(24*parte,24*(parte+1))]
    def arquivo(s):
        return OUT/f"lote/{s}.npz"
    inicio=time.monotonic()
    while not all(arquivo(s).exists() for s in sementes):
        if time.monotonic()-inicio>=aguardar:
            print("faltam sementes",parte,flush=True)
            return
        time.sleep(4)
    bandas=[]
    potencia=[]
    for i in range(0,len(sementes),8):
        a=[]
        see=[]
        for s in sementes[i:i+8]:
            k,j=divmod(s-P["inicio"],P["passo_seed"])
            with np.load(arquivo(s)) as z:
                assert z["seed"]==s and z["fnl"]==P["f"][k]
                n=z["n"]
                assert n.shape==(1 if j<P["cal"] else 5,len(m.w),4)
                assert n.dtype==np.uint16 and z["see"].shape==(2,len(m.w))
                a.append(n)
                see.append(np.vstack([n[0,:,0],z["see"]]))
        potencia.append(m.decompor(np.array(see)))
        y=np.concatenate(a)
        v=np.concatenate([m.medir(y[l:l+20]) for l in range(0,len(y),20)])
        split=np.split(v,np.cumsum([len(z) for z in a])[:-1])
        for w in split:
            b=np.full((5,*w.shape[1:]),np.nan)
            b[:len(w)]=w
            bandas.append(b)
    tmp=path.with_suffix(".part.npz")
    np.savez_compressed(tmp,seed=sementes,y=bandas,see=np.concatenate(potencia))
    tmp.replace(path)
    print("parte medida",parte,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--espera",type=int,default=0)
    p.add_argument("--partes",type=int,nargs="+",default=range(12))
    args=p.parse_args()
    (OUT/"bandas").mkdir(exist_ok=True)
    t,g=geometria()
    m=Medidas(t,g)
    postos=dict(m.postos)
    postos.update({f"{k}_{p}":q.shape[1] for (k,p),q in m.locais.items()})
    (OUT/"postos.json").write_text(json.dumps(postos,indent=2))
    if not (OUT/"treino.npz").exists():
        treino(m,t)
    for parte in args.partes:
        bloco(m,parte,args.espera)
