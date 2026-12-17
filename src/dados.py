"""Leitura dos dados públicos de LRG do DESI (Zhou et al. 2023) no formato comum do projeto.

Contrato (combinado com o Codex): carregar_tabela() devolve um dicionário com
  hpix  índices RING dos pixels válidos
  n     contagens inteiras
  fpix  fração de área (FRACAREA)
  s     matriz N×K dos mapas de sistemática (unidades físicas, sem padronizar)
  nomes nomes dos K mapas
  regiao rótulo por pixel: 'norte' (BASS/MzLS), 'decals', 'des'
  nside, area_pix_deg2
  peso_linear_publico  densidade prevista pela regressão linear dos autores (objetos/deg²)
"""
from __future__ import annotations

from pathlib import Path

import fitsio
import healpy as hp
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
LRG = RAIZ / "dados" / "lrg_xcorr"
TABELA = LRG / "misc" / "imaging_systematics_maps_and_weights_256.fits"
ESTRELAS = LRG / "misc" / "pixweight-dr7.1-0.22.0_stardens_64_ring.fits"
DES = LRG / "misc" / "hp_in_des_256_ring.fits.gz"

# profundidades em ivar de fluxo (nanomaggies^-2) viram magnitude-limite 5σ
PROFUNDIDADES = ["GALDEPTH_G", "GALDEPTH_R", "GALDEPTH_Z", "PSFDEPTH_G", "PSFDEPTH_R",
                 "PSFDEPTH_Z", "PSFDEPTH_W1", "PSFDEPTH_W2"]
MAPAS = ["EBV", "estrelas", *PROFUNDIDADES, "PSFSIZE_G", "PSFSIZE_R", "PSFSIZE_Z",
         "NOBS_G", "NOBS_R", "NOBS_Z"]


def _mag_profundidade(ivar):
    ivar = np.asarray(ivar, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -2.5 * (np.log10(5.0 / np.sqrt(ivar)) - 9.0)


def _estrelas_256(hpix):
    m = fitsio.read(ESTRELAS)
    col = [c for c in m.dtype.names if "STARDENS" in c.upper()]
    if col:
        v = np.asarray(m[col[0]], float)
        nside_e = hp.npix2nside(len(v))
    else:                                        # tabela com HPXPIXEL + valor
        v = np.asarray(m[m.dtype.names[-1]], float)
        nside_e = hp.npix2nside(len(v))
    theta, phi = hp.pix2ang(256, hpix)
    return v[hp.ang2pix(nside_e, theta, phi)]


def regioes(ra, dec, hpix):
    """norte = BASS/MzLS (DEC > 32.375 no hemisfério galáctico norte); DES pelo mapa público."""
    des = hp.read_map(DES, verbose=False) if "verbose" in hp.read_map.__code__.co_varnames else hp.read_map(DES)
    em_des = des[hpix] > 0
    _, lat = hp.Rotator(coord=["C", "G"])(ra, dec, lonlat=True)   # correção do Codex 1 (17/12)
    ngc = lat > 0   # latitude galáctica positiva
    norte = (dec > 32.375) & ngc
    r = np.full(len(hpix), "decals", dtype=object)
    r[norte] = "norte"
    r[em_des & ~norte] = "des"
    return r


def carregar_tabela(bin: int = 1, amostra: str = "main", fpix_min: float = 0.2,
                    nobs_min: int = 1, regiao: str | None = None) -> dict:
    d = fitsio.read(TABELA)
    hpix = np.asarray(d["HPXPIXEL"], np.int64)
    fpix = np.asarray(d["FRACAREA"], float)
    n = np.asarray(d[f"{amostra}_bin_{bin}_nobj"], float)
    n = np.nan_to_num(n, nan=0.0)

    cols = []
    for nome in MAPAS:
        if nome == "estrelas":
            cols.append(_estrelas_256(hpix))
        elif nome in PROFUNDIDADES:
            cols.append(_mag_profundidade(d[nome]))
        else:
            cols.append(np.asarray(d[nome], float))
    s = np.column_stack(cols)

    ok = (fpix > fpix_min) & np.all(np.isfinite(s), axis=1)
    for b in ("G", "R", "Z"):
        ok &= np.asarray(d[f"NOBS_{b}"]) >= nobs_min
    rot = regioes(np.asarray(d["RA"], float), np.asarray(d["DEC"], float), hpix)
    if regiao is not None:
        ok &= rot == regiao

    peso_pub = np.asarray(d[f"{amostra}_bin_{bin}_weights"], float)
    return dict(hpix=hpix[ok], n=np.rint(n[ok]).astype(np.int64), fpix=fpix[ok], s=s[ok],
                nomes=list(MAPAS), regiao=rot[ok], nside=256,
                area_pix_deg2=hp.nside2pixarea(256, degrees=True),
                peso_linear_publico=peso_pub[ok],
                ra=np.asarray(d["RA"], float)[ok], dec=np.asarray(d["DEC"], float)[ok])


if __name__ == "__main__":
    t = carregar_tabela()
    print(f"{len(t['hpix'])} pixels válidos, {t['n'].sum()} LRGs no bin 1")
    print({r: int((t['regiao'] == r).sum()) for r in ("norte", "decals", "des")})
    for k, nome in enumerate(t["nomes"]):
        x = t["s"][:, k]
        print(f"{nome:12s} {np.percentile(x, 1):9.3f} {np.median(x):9.3f} {np.percentile(x, 99):9.3f}")
