"""Sorteio usa apenas índices de pixel da máscara Sul."""
from pathlib import Path
import numpy as np
import healpy as hp
import json

root = Path(__file__).resolve().parents[1]
out = root/"saidas/c6"
with np.load(root/"saidas/c3/atributos.npz") as a:
    pais = np.unique(hp.ring2nest(256, a["hpix"])//1024)
rng = np.random.default_rng(61001)
p = rng.permutation(pais)
d = len(p)//2
plano = dict(semente=61001, desenvolvimento=p[:d].tolist(), teste=p[d:].tolist(),
             criterio="Todos os pares dos 30 extras, GAM de um passo com os 16, "
             "log-score de Poisson fora da dobra em cinco partes do desenvolvimento. "
             "Reajustar o vencedor com GAM exato em todo desenvolvimento. "
             "Pontuar na reserva contra 16, 46 e P10 r+z sem retreino. "
             "IC por reamostragem de pais da reserva, previsões fixas.")
(out/"plano.json").write_text(json.dumps(plano, indent=2))
print(d,len(p)-d)
