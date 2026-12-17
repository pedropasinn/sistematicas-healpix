"""Compressão harmônica com a mesma máscara em todos os céus."""
import argparse
import numpy as np
import time
from src.fnl import OUT, NS, CAL, VAL
from src.fnl.ceus import preparar,geometrias
from src.fnl.bandas import Bandas,estatisticas


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--parte",type=int,default=0)
    p.add_argument("--partes",type=int,default=1)
    p.add_argument("--lote",choices=["cal","teste","dados","prontos"],default="prontos")
    args=p.parse_args()
    t=preparar()
    geo=geometrias(t)
    bs={ns:Bandas(geo[ns],t["taxa"]) for ns in NS}
    pasta=OUT/"bandas_v2"
    pasta.mkdir(exist_ok=True)
    if args.lote=="dados":
        r=geo[64]
        n=np.column_stack([r["soma"](v) for v in t["real"].T])
        np.save(pasta/"dados.npy",estatisticas(bs,n[None])[0])
        return
    ini=time.monotonic()
    feitos=0
    for lote,ids in [("cal",CAL),("teste",VAL)]:
        if args.lote not in (lote,"prontos"):
            continue
        for i in ids[args.parte::args.partes]:
            arq=pasta/f"{i}.npy"
            if arq.exists():
                continue
            origem=OUT/"ceus_v2"/arq.name
            if args.lote=="prontos" and not origem.exists():
                continue
            s=estatisticas(bs,np.load(origem))
            assert np.isfinite(s).all()
            tmp=arq.with_suffix(".part.npy")
            np.save(tmp,s)
            tmp.replace(arq)
            if feitos%5==0:
                print(i,s.shape,feitos,round(time.monotonic()-ini,1),flush=True)
            feitos+=1


if __name__=="__main__":
    main()
