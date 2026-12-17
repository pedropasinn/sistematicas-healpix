"""Experimentos do bin 1. Execute a partir da raiz do projeto."""
import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "saidas/c2/cache"
CACHE.mkdir(parents=True, exist_ok=True)
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
for k in ("TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
    os.environ[k] = str(CACHE)
os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True

from src import vazamento as V


def simular(i):
    with V.limites(not args.completo, args.ns):
        for fam in args.familias:
            destino = pasta / f"{i:05d}_{fam}.csv"
            if destino.exists():
                continue
            inicio = time.monotonic()
            linhas = list(V.analisar(t, baixo, i, [fam], args.metodos, args.geometrias,
                                     not args.completo, args.mocks))
            with destino.with_suffix(".part").open("w") as arq:
                w = csv.DictWriter(arq, fieldnames=linhas[0])
                w.writeheader()
                w.writerows(linhas)
            destino.with_suffix(".part").replace(destino)
            print(i, fam, round(time.monotonic()-inicio, 1), "s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inicio", type=int, default=0)
    ap.add_argument("--quantidade", type=int, default=10)
    ap.add_argument("--ns", type=int, choices=[64, 128, 256], default=64)
    ap.add_argument("--processos", type=int, choices=range(1, 5), default=4)
    ap.add_argument("--completo", action="store_true", help="Hiperparâmetros de src.metodos")
    ap.add_argument("--nome", default="piloto")
    ap.add_argument("--mocks", type=Path, default=V.MOCKS)
    ap.add_argument("--familias", nargs="+", default=list(V.FAMILIAS), choices=V.FAMILIAS)
    ap.add_argument("--metodos", nargs="+", default=list(V.METODOS), choices=V.METODOS)
    ap.add_argument("--geometrias", nargs="+", type=int, default=list(V.GEOM), choices=V.GEOM)
    args = ap.parse_args()
    pasta = V.OUT / args.nome
    pasta.mkdir(parents=True, exist_ok=True)
    config = json.dumps({k:v for k,v in vars(args).items() if k not in
                         ("processos", "inicio", "quantidade")}, default=str, indent=2)
    cfg = pasta / "parametros.json"
    if cfg.exists() and cfg.read_text() != config:
        ap.error("Configuração distinta. Escolha outro --nome.")
    cfg.write_text(config)
    t = V.carregar(args.mocks)
    baixo = V.rebaixar(t, args.ns)
    import torch
    import lightgbm
    torch.set_num_threads(1)
    ids = range(args.inicio, args.inicio+args.quantidade)
    with get_context("fork").Pool(args.processos) as pool:
        list(pool.imap_unordered(simular, ids))
