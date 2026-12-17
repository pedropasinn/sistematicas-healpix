"""Rotinas da rodada 6. Os programas devem rodar da raiz com PYTHONPATH=."""
from pathlib import Path
import numpy as np
from src import vazamento as V

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"saidas/c6"
FIG = OUT/"figuras"
FIG.mkdir(parents=True, exist_ok=True)
P10 = ("seeing_q10_r", "seeing_q10_z")


def ler():
    t = V.carregar()
    with np.load(ROOT/"saidas/c3/atributos.npz") as g:
        m = np.isin(t["hpix"], g["hpix"])
        np.testing.assert_array_equal(t["hpix"][m], g["hpix"])
        x = g["x"]
        np.testing.assert_array_equal(t["s"][m], x[:, :16])
        nomes = list(g["nomes"])
        v = x[:, [nomes.index(k) for k in P10]]
        t.update(m=m, x=x, atributos=nomes, d=g["dobras"],
                 pai=V.pais(t["hpix"], 256, 8), visitas=v)
    return t


def sul(t):
    m = t["m"]
    return dict(hpix=t["hpix"][m], fpix=t["fpix"][m], n=t["n"][m], nside=256,
                s=np.c_[t["s"][m], t["visitas"]], nomes=t["nomes"]+list(P10), cl=t["cl"])


def logscore(eta, y, f):
    """Poisson relativo ao uniforme, média perfilada, uma coluna por modelo."""
    z = np.exp(eta)
    z /= np.average(z, weights=f, axis=0)
    return y[:, None]*np.log(z)-y.sum()/f.sum()*f[:, None]*(z-1)
