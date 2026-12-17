"""Roda os métodos de referência nos dados reais (LRG bin 1) e compara com os pesos públicos.

Uso: .venv/bin/python scripts/rodar_referencias.py [metodo ...]
Saída: saidas/referencias/F_<metodo>.npy e saidas/referencias/resumo.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dados import carregar_tabela  # noqa: E402
from src import espectro as E  # noqa: E402
from src.metodos import normalizar, prever_fora_da_dobra  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "saidas" / "referencias"
OUT.mkdir(parents=True, exist_ok=True)

t = carregar_tabela(bin=1)
n, fpix, s, hpix, nside = t["n"], t["fpix"], t["s"], t["hpix"], t["nside"]
rng = np.random.default_rng(42)
import os, healpy as hp
GEOM = os.environ.get("DOBRAS", "aleatorias")
if GEOM == "aleatorias":
    dobras = rng.integers(0, 5, len(n))          # pixels aleatórios, como no paper
else:                                            # blocos: pais de nside NS sorteados em 5 dobras
    ns = int(GEOM.split("_")[1])
    pai = hp.ring2nest(nside, hpix) // (nside // ns) ** 2
    u, inv = np.unique(pai, return_inverse=True)
    dobras = rng.integers(0, 5, len(u))[inv]
    OUT = OUT.parent / f"referencias_{GEOM}"
    OUT.mkdir(parents=True, exist_ok=True)

metodos = sys.argv[1:] or ["linear", "quadratica", "boost", "rede", "gam"]
Fs = {"sem_peso": np.ones(len(n)),
      "linear_publico": normalizar(np.nan_to_num(np.nanmean(t["peso_linear_publico"]) / t["peso_linear_publico"], nan=1.0), fpix)}  # a coluna pública é o peso 1/F
for m in metodos:
    arq = OUT / f"F_{m}.npy"
    if arq.exists():
        Fs[m] = np.load(arq)
        continue
    t0 = time.time()
    sementes = (0, 1, 2) if m == "rede" else (0,)
    Fs[m] = prever_fora_da_dobra(m, n, fpix, s, dobras, sementes=sementes)
    np.save(arq, Fs[m])
    print(f"{m}: {time.time() - t0:.0f} s", flush=True)

bordas = np.array([2, 4, 6, 8, 10, 15, 20, 30, 50, 80, 130, 200, 300])
resumo = {}
for m, F in Fs.items():
    if not np.all(np.isfinite(F)):
        print(f"{m}: F com NaN, pulado")
        continue
    w = 1.0 / F
    chi, por = E.chi2_densidade(n, fpix, s, peso=w)
    d = E.sobredensidade(n, fpix, peso=w)
    cl = E.pseudo_cl(nside, hpix, d, fpix, lmax=300) - E.ruido_poisson(n, fpix, nside, peso=w)
    lc, cb = E.binar(cl, bordas)
    resumo[m] = dict(chi2=round(chi, 1), chi2_por_mapa=dict(zip(t["nomes"], np.round(por, 1).tolist())),
                     ell=lc.round(1).tolist(), cl=cb.tolist(),
                     F_p1_p99=[float(np.percentile(F, 1)), float(np.percentile(F, 99))])
    print(f"{m:15s} χ²={chi:9.1f}  C_ℓ(2-4)={cb[0]:.2e}  C_ℓ(10-15)={cb[4]:.2e}  C_ℓ(80-130)={cb[9]:.2e}")
json.dump(resumo, open(OUT / "resumo.json", "w"), indent=1, ensure_ascii=False)
