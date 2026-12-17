"""Roda a rede em grafo (E) nos dados reais e em céus simulados. Feito para GPU (Colab).

Uso: python scripts/rodar_grafo.py --dados --mocks 'saidas/mocks/colab_0' --max 20
Saídas: saidas/grafo/F_dados_<geom>.npy e saidas/mocks_metodos/*_grafo_<geom>.json
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.dados import carregar_tabela  # noqa: E402
from src import espectro as E  # noqa: E402
from src.dobras import aleatorias, blocos  # noqa: E402
from src.grafo import laplaciano, prever_grafo  # noqa: E402
from src.metodos import normalizar  # noqa: E402
from scripts.rodar_mocks_metodos import BORDAS  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dados", action="store_true")
p.add_argument("--mocks", default="")
p.add_argument("--max", type=int, default=20)
p.add_argument("--familias", default="limpo,nao_local,nao_linear")
p.add_argument("--geometrias", default="blocos_8,aleatorias")
a = p.parse_args()

t = carregar_tabela(bin=1)
n0, fpix, s, hpix, nside = t["n"], t["fpix"], t["s"], t["hpix"], t["nside"]
Lt = laplaciano(hpix, nside)
OUT = RAIZ / "saidas" / "grafo"
OUT.mkdir(parents=True, exist_ok=True)
MM = RAIZ / "saidas" / "mocks_metodos"
MM.mkdir(parents=True, exist_ok=True)


def dobras_de(geom, semente):
    if geom == "aleatorias":
        return aleatorias(hpix, 5, semente)
    d = blocos(hpix, int(geom.split("_")[1]), 5, semente)
    return d[0] if isinstance(d, tuple) else d


def clb(n, peso):
    d = E.sobredensidade(n, fpix, peso=peso)
    cl = E.pseudo_cl(nside, hpix, d, fpix, lmax=300) - E.ruido_poisson(n, fpix, nside, peso=peso)
    return E.binar(cl, BORDAS)[1].tolist()


if a.dados:
    for g in a.geometrias.split(","):
        arq = OUT / f"F_dados_{g}.npy"
        if arq.exists():
            continue
        t0 = time.time()
        F = prever_grafo(n0, fpix, s, hpix, dobras_de(g, 42), Lt=Lt, log=print)
        np.save(arq, F)
        w = 1 / F
        print(f"dados {g}: {time.time()-t0:.0f} s  χ²={E.chi2_densidade(n0, fpix, s, peso=w)[0]:.1f}  "
              f"cl={np.round(clb(n0, w), 7).tolist()}", flush=True)

arqs = sorted(f for pasta in sorted(glob.glob(a.mocks)) for f in glob.glob(f"{pasta}/mock_*.npz"))[: a.max] if a.mocks else []
for arq in arqs:
    z = np.load(arq)
    sem = int(Path(arq).stem.split("_")[1])
    for fam in a.familias.split(","):
        for g in a.geometrias.split(","):
            dest = MM / f"{Path(arq).parent.name}_{Path(arq).stem}_{fam}_grafo_{g}.json"
            if dest.exists():
                continue
            n = z["n_limpo"] if fam == "limpo" else z[f"n_{fam}"]
            Fv = np.ones(len(n)) if fam == "limpo" else z[f"F_{fam}"].astype(float)
            t0 = time.time()
            F = prever_grafo(n, fpix, s, hpix, dobras_de(g, sem), Lt=Lt)
            w = 1 / F
            out = dict(arquivo=arq, familia=fam, metodo="grafo", geom=g, segundos=round(time.time() - t0, 1),
                       cl_mit=clb(n, w), cl_limpo=clb(z["n_limpo"], None), cl_oraculo=clb(n, 1 / normalizar(Fv, fpix)),
                       chi2=float(E.chi2_densidade(n, fpix, s, peso=w)[0]),
                       erro_F=float(np.sqrt(np.sum(fpix * (F / normalizar(Fv, fpix) - 1) ** 2) / np.sum(fpix))))
            dest.write_text(json.dumps(out))
            print(f"{dest.name}: {out['segundos']} s, erro_F={out['erro_F']:.4f}", flush=True)
print("fim", flush=True)
