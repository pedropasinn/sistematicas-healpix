"""Produção incremental de contagens correlacionadas em 64. Divisível por índice."""
import argparse
import time
import numpy as np
from src.fnl import OUT,F,CAL,VAL
from src.fnl.ceus import contexto,geometrias,realizacao,teoria,inovacoes,campos,preparar


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--lote",choices=["cal","teste"],required=True)
    p.add_argument("--parte",type=int,default=0)
    p.add_argument("--partes",type=int,default=1)
    args=p.parse_args()
    teste=args.lote=="teste"
    t,fatores=contexto() if teste else (preparar(),None)
    geo=geometrias(t)
    t["teo"]={f:teoria(f) for f in F}
    for f in F:
        with np.load(OUT/f"nativo_{f}/mock_29000.npz") as g:
            d=next(campos(t,29000,t["teo"][f],False))
            np.testing.assert_allclose(d,g["delta"],rtol=1e-6,atol=1e-7)
    pasta=OUT/"ceus_v2"
    pasta.mkdir(exist_ok=True)
    inicio=time.monotonic()
    for j,i in enumerate((VAL if teste else CAL)[args.parte::args.partes]):
        arq=pasta/f"{i}.npy"
        if arq.exists():
            continue
        a0=inovacoes(i)
        a=np.stack([realizacao(t,fatores,geo,i,f,teste,a0) for f in F])
        assert 0<=a.min() and a.max()<65536
        tmp=arq.with_suffix(".part.npy")
        np.save(tmp,a.astype("uint16"))
        tmp.replace(arq)
        if j%5==0:
            print(i,a.shape,round(time.monotonic()-inicio,1),flush=True)


if __name__=="__main__":
    main()
