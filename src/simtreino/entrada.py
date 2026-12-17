"""Geometria fixa e campos de treino independentes. Nenhum peso real entra no modelo."""
from hashlib import sha256
from pathlib import Path
import shutil
import urllib.request

import numpy as np

from src import dados, mocks, vazamento as V

URL = "https://data.desi.lbl.gov/public/papers/c3/lrg_xcorr_2023/v1/"
NZ = "redshift_dist/main_lrg_pz_dndz_iron_v0.4_dz_0.02.txt"
NBAR = 4.3095080590833605  # desenho do simulador da rodada 1
INICIO = 10000


def assinatura(*vetores):
    h = sha256()
    for x in vetores:
        h.update(np.ascontiguousarray(x))
    return h.hexdigest()


def arquivo(pasta, relativo):
    local = dados.LRG / relativo
    if local.exists():
        return local
    dest = pasta / "desi" / relativo
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        parcial = dest.with_suffix(".part")
        with urllib.request.urlopen(URL+relativo, timeout=180) as r, parcial.open("wb") as f:
            shutil.copyfileobj(r, f)
        parcial.replace(dest)
    return dest


def entrada(pasta, ns):
    for nome in ("ESTRELAS", "TABELA", "DES"):
        setattr(dados, nome, arquivo(pasta, "misc/"+getattr(dados, nome).name))
    t = dados.carregar_tabela(bin=1)
    # Nem mesmo propagar as contagens do catálogo para os pais.
    t["n"] = np.zeros(len(t["hpix"]))
    del t["peso_linear_publico"]
    geo = V.MOCKS / "geometria.npz"
    if geo.exists():
        with np.load(geo) as g:
            for k in ("hpix", "fpix", "regiao"):
                np.testing.assert_array_equal(t[k], g[k])
            t["cl"], t["cg"] = g["cl_pix"], g["cl_gauss"]
    else:
        nz = np.genfromtxt(arquivo(pasta, NZ), names=True)
        z = (nz["zmin"]+nz["zmax"])/2
        t["cl"] = mocks.teoria(z, nz["bin_1_combined"])["cl_pix"]
        t["cg"] = mocks.espectro_gaussiano(t["cl"])[0]
    r = V.rebaixar(t, ns)
    r["e"] = NBAR * (256//ns)**2 * r["fpix"]
    return t, r


def gravar(dest, **dados_np):
    parcial = dest.with_suffix(".part.npz")
    np.savez(parcial, **dados_np)
    parcial.replace(dest)


def banco(t, r, pasta, quantidade, bloco=32):
    chave = assinatura(t["hpix"], t["fpix"], t["cg"], r["hpix"])
    pasta = Path(pasta)/("delta_"+chave[:16])
    pasta.mkdir(parents=True, exist_ok=True)
    for k in range(0, quantidade, bloco):
        n = min(bloco, quantidade-k)
        dest = pasta/f"{INICIO+k}_{n}.npz"
        if not dest.exists():
            campos = np.empty((n, len(r["hpix"])), np.float32)
            for j in range(n):
                rng = np.random.default_rng(INICIO+k+j)
                d = mocks.campo_lognormal(t["hpix"], 256, t["cg"], rng)
                campos[j] = r["media"](d)
            gravar(dest, delta=campos, chave=chave)
        with np.load(dest) as a:
            if str(a["chave"]) != chave:
                raise ValueError("Banco de campos incompatível")
            yield k, a["delta"]
        if (k+n) % 128 == 0 or k+n == quantidade:
            print("Campos disponíveis", k+n, flush=True)
