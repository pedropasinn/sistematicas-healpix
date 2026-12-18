"""Contratos da rodada 12. Não regrava nenhum insumo de C9."""
import numpy as np
from src.fnl import OUT as C9, ROOT, CAL, VAL, EDGES, METODOS, PAIRS

OUT=ROOT/"saidas/c12"
FIG=OUT/"figuras"
FIG.mkdir(parents=True,exist_ok=True)
EXTRA=range(120000,120256)
LIMIAR=range(120256,120480)
RESERVA=range(120480,120800)
NOVOS=range(EXTRA.start,RESERVA.stop)
BASE="p18"


def arquivo(i):
    return OUT/f"limpos/{i}.npz"


def contagens(ids,bins=None):
    """Só a realização de f=0, sem contaminação. Pixels 64 em ordem RING."""
    def ler(i):
        if i in NOVOS:
            with np.load(arquivo(i)) as g:
                return g["n"]
        return np.load(C9/f"ceus_v2/{i}.npy",mmap_mode="r")[0,0]
    return np.stack([ler(i) if bins is None else ler(i)[:,bins] for i in ids])


def comprimir(n,pai):
    """(céu, pixel64, bin) para (céu, pixel32, bin), conservando as contagens."""
    return np.stack([np.column_stack([np.bincount(pai,v) for v in y.T]) for y in n])


def bandas9(ids,ns=32):
    return np.stack([np.load(C9/f"bandas_v2/{i}.npy")[:,0,int(ns==64),METODOS.index(BASE)]
                     for i in ids])
