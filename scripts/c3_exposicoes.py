"""Treino em NSIDE 256 e medições para cada realização no Sul."""
from pathlib import Path
import os
import sys
import json
import argparse
import time
import multiprocessing as mp

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
OUT = RAIZ/"saidas/c3"
CACHE = OUT/"cache"
CACHE.mkdir(parents=True, exist_ok=True)
(OUT/"figuras").mkdir(exist_ok=True)
for k in ("TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
    os.environ[k] = str(CACHE)
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from src import exposicao_feats as E


def rodar(i):
    final = pasta / f"cls_{i}.csv"
    if final.exists() and not args.refazer:
        return
    ini = time.monotonic()
    cls, chi, ganho = E.executar(t, i, cortes, ["linear", "boost"])
    for prefixo, dados in zip(["chi", "ganho", "cls"], [chi, ganho, cls]):
        destino = pasta / f"{prefixo}_{i}.csv"
        dados.to_csv(destino.with_suffix(".part"), index=False)
        destino.with_suffix(".part").replace(destino)
    print(i, round(time.monotonic()-ini, 1), "s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quantidade", type=int, default=10, choices=range(1, 51))
    ap.add_argument("--processos", type=int, default=3, choices=range(1, 5))
    ap.add_argument("--refazer", action="store_true")
    args = ap.parse_args()
    pasta = OUT/"exposicoes"
    pasta.mkdir(exist_ok=True)
    t = E.carregar()
    meta = {k:t[k] for k in ("area", "area_sul", "n_sul", "nomes")}
    meta["sementes"] = list(range(args.quantidade))
    cortes = {}
    for reg in ("sul", "decals", "des"):
        m = np.ones(len(t["h"]), bool) if reg == "sul" else t["regiao"] == reg
        cortes[reg] = E.grupos(t["x"][m], t["f"][m])
        meta[reg] = dict(pixels=int(m.sum()), objetos=int(t["n"][m].sum()),
                         blocos=len(np.unique(t["pai"][m])), dobras=np.bincount(t["d"][m]).tolist())
    print(meta, flush=True)
    (pasta/"meta.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(OUT/"atributos.npz", hpix=t["h"], x=t["x"], nomes=t["nomes"],
                        fpix=t["f"], dobras=t["d"], regiao=t["regiao"].astype(str))
    with mp.get_context("fork").Pool(args.processos) as pool:
        list(pool.imap_unordered(rodar, range(-1, args.quantidade)))
