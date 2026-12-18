"""Recalibração espectral em todas as bases, incluindo o ruído após projetar."""
import argparse
import numpy as np
from src.fnl import FAMILIAS
from src.fnl.rodada12 import C9,OUT,CAL,VAL,RESERVA,NOVOS,contagens,comprimir,bandas9
from src.fnl.bandas import Bandas
from src.fnl.ceus import preparar,geometrias
from src.fnl.naolinear12 import modelos,arquivo_inj,Projecoes


def dados(ids,grupo):
    if grupo=="novos":
        return contagens(ids)
    if grupo in ("distinta","interacao"):
        def ler(i):
            with np.load(arquivo_inj(i)) as z:
                assert z["seed"]==i
                return z[grupo]
        return np.stack([ler(i) for i in ids])
    k=FAMILIAS.index("nao_linear") if grupo=="original" else 0
    return np.concatenate([np.load(C9/f"ceus_v2/{i}.npy",mmap_mode="r")[:,k] for i in ids])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--retomar",action="store_true")
    args=parser.parse_args()
    t=preparar()
    g=geometrias(t)
    b=Bandas(g[32],t["taxa"])
    met=Projecoes(b,modelos(t)[1])
    np.savez(OUT/"ruidos.npz",**met.shot)
    for nome,ids in [("cal",CAL),("novos",NOVOS),("val",VAL),("original",VAL),
                     ("distinta",RESERVA),("interacao",RESERVA)]:
        if args.retomar and (OUT/f"espectros_{nome}.npz").exists():
            with np.load(OUT/f"espectros_{nome}.npz") as arq:
                if set(arq.files)==set(met.shot):
                    continue
        col={k:[] for k in met.shot}
        passo=8 if nome in ("cal","val","original") else 24
        for i in range(0,len(ids),passo):
            n=dados(ids[i:i+passo],nome)
            y=comprimir(n,b.r["pai"])
            np.testing.assert_array_equal(n.sum(1),y.sum(1))
            v=met.medir(y)
            for k in col:
                col[k].append(v[k])
        s={k:np.concatenate(v).reshape(len(ids),-1,7,10) for k,v in col.items()}
        if nome in ("cal","val"):
            np.testing.assert_allclose(s["p18"],bandas9(ids),rtol=1.e-8,atol=1.e-14)
        if nome=="novos":
            np.testing.assert_allclose(s["p18"][:,0],np.load(OUT/"limpos32.npy"),atol=1.e-14)
        np.savez(OUT/f"espectros_{nome}.npz",**s)
        print(nome,s["p18"].shape,flush=True)


if __name__=="__main__":
    main()
