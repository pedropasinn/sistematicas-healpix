"""Estimador de C_ℓ e painel de métricas comuns a todos os métodos.

Local: pseudo-C_ℓ com healpy.anafast sobre o mapa mascarado, sempre com a
mesma máscara entre dados e mocks; a comparação entre métodos é relativa
(C_ℓ mitigado contra C_ℓ verdadeiro passando pelo mesmo estimador). A versão
com acoplamento de modos (NaMaster) roda no Colab.
"""
from __future__ import annotations

import numpy as np
import healpy as hp


def mapa_cheio(nside: int, hpix: np.ndarray, valores: np.ndarray, vazio=0.0) -> np.ndarray:
    m = np.full(hp.nside2npix(nside), vazio, dtype=float)
    m[hpix] = valores
    return m


def sobredensidade(n: np.ndarray, fpix: np.ndarray, peso: np.ndarray | None = None) -> np.ndarray:
    """δ_i = w_i n_i / (f_pix,i n̄) − 1, com n̄ = Σ w n / Σ f_pix (restrição integral incluída)."""
    w = np.ones_like(fpix) if peso is None else peso
    nb = np.sum(w * n) / np.sum(fpix)
    return w * n / (fpix * nb) - 1.0


def pseudo_cl(nside: int, hpix: np.ndarray, delta: np.ndarray, fpix: np.ndarray,
              lmax: int | None = None) -> np.ndarray:
    """Pseudo-C_ℓ de δ ponderado por f_pix, corrigido por f_sky efetivo (aproximação)."""
    lmax = lmax or 3 * nside - 1
    m = mapa_cheio(nside, hpix, delta * fpix)
    cl = hp.anafast(m, lmax=lmax, use_pixel_weights=False)
    fsky = np.sum(fpix**2) / hp.nside2npix(nside)
    return cl / fsky


def ruido_poisson(n: np.ndarray, fpix: np.ndarray, nside: int, peso: np.ndarray | None = None) -> float:
    """Ruído de disparo do pseudo-C_ℓ de pseudo_cl: o mapa é m_i = δ_i f_i, cuja parte de
    Poisson tem variância w_i² n_i / n̄² (n̄ por pixel cheio); para ruído branco,
    pseudo-C_ℓ = Ω_pix Σ var_i / N_pix, e dividimos pelo mesmo f_sky = Σ f² / N_pix."""
    w = np.ones_like(fpix) if peso is None else peso
    nb = np.sum(w * n) / np.sum(fpix)
    return float(hp.nside2pixarea(nside) * np.sum(w**2 * n) / (nb**2 * np.sum(fpix**2)))


def bins_ell(lmin=2, lmax=500, largura_log=0.12, lin_ate=20):
    """Bins: unitários até lin_ate (escala de f_NL), depois logarítmicos."""
    bordas = list(range(lmin, lin_ate + 1))
    e = lin_ate + 1
    while e < lmax:
        bordas.append(e)
        e = max(e + 1, int(np.round(e * 10 ** largura_log)))
    bordas.append(lmax + 1)
    return np.array(bordas)


def binar(cl: np.ndarray, bordas: np.ndarray):
    ell = np.arange(len(cl))
    lc, cb = [], []
    for a, b in zip(bordas[:-1], bordas[1:]):
        s = slice(a, min(b, len(cl)))
        if s.start >= len(cl):
            break
        lc.append(ell[s].mean())
        cb.append(cl[s].mean())
    return np.array(lc), np.array(cb)


# ---------- testes contra os mapas (estilo Rezaie et al. 2020, Fig. 14/24) ----------

def densidade_media_por_mapa(n, fpix, s, peso=None, nbins=8):
    """Para cada mapa k: densidade relativa média em bins (quantis) de s_k e erro."""
    w = np.ones_like(fpix) if peso is None else peso
    nb = np.sum(w * n) / np.sum(fpix)
    saida = []
    for k in range(s.shape[1]):
        x = s[:, k]
        bordas = np.quantile(x, np.linspace(0.005, 0.995, nbins + 1))
        idx = np.clip(np.digitize(x, bordas) - 1, 0, nbins - 1)
        rel = np.array([np.sum((w * n)[idx == j]) / (nb * np.sum(fpix[idx == j])) for j in range(nbins)])
        cnt = np.array([np.sum(n[idx == j]) for j in range(nbins)])
        err = rel / np.sqrt(np.maximum(cnt, 1))            # só Poisson; covariância real vem dos mocks
        cen = np.array([np.median(x[idx == j]) for j in range(nbins)])
        saida.append((cen, rel, err))
    return saida


def chi2_densidade(n, fpix, s, peso=None, nbins=8):
    """χ² somado sobre mapas de (densidade relativa − 1) com erro Poisson; a calibração
    da distribuição é feita com os mocks nulos (nunca com graus de liberdade nominais)."""
    tot = 0.0
    por_mapa = []
    for cen, rel, err in densidade_media_por_mapa(n, fpix, s, peso, nbins):
        c = float(np.sum(((rel - 1) / err) ** 2))
        por_mapa.append(c)
        tot += c
    return tot, np.array(por_mapa)


def cross_cl_mapas(nside, hpix, delta, fpix, s, lmax=None):
    """C_ℓ cruzado entre δ e cada mapa padronizado (sinal de contaminação residual)."""
    lmax = lmax or 3 * nside - 1
    md = mapa_cheio(nside, hpix, delta * fpix)
    fsky = np.sum(fpix**2) / hp.nside2npix(nside)
    out = []
    for k in range(s.shape[1]):
        z = (s[:, k] - s[:, k].mean()) / s[:, k].std()
        ms = mapa_cheio(nside, hpix, z * fpix)
        out.append(hp.anafast(md, ms, lmax=lmax) / fsky)
    return np.array(out)
