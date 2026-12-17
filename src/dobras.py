"""Partições RING sem uso das contagens de galáxias."""

import healpy as hp
import numpy as np


def _validar(hpix, k):
    if np.ndim(hpix) != 1 or not isinstance(k, (int, np.integer)) or not 2 <= k <= len(hpix):
        raise ValueError("Use um vetor de pixels e 2 <= k <= número de pixels")


def aleatorias(hpix, k, semente):
    """Cada dobra tem piso ou teto de N/k pixels."""
    _validar(hpix, k)
    return np.random.default_rng(semente).permutation(len(hpix)) % k


def regioes(hpix, rotulo_regiao):
    """Uma dobra por rótulo, na ordem de np.unique(rotulo_regiao)."""
    r = np.asarray(rotulo_regiao)
    if r.shape != np.shape(hpix) or r.ndim != 1:
        raise ValueError("Forneça um rótulo por pixel")
    if r.dtype.kind in 'fc' and not np.isfinite(r).all():
        raise ValueError("Região desconhecida")
    nomes, inverso = np.unique(r, return_inverse=True)
    _validar(hpix, len(nomes))
    return inverso


def _mapas_dr9(hpix, nside):
    """Lê apenas os atributos necessários, inclusive para submáscaras."""
    from .dados import TABELA
    import fitsio

    if nside != 256:
        raise ValueError("Forneça profundidade e ebv para outros nside")
    t = fitsio.read(TABELA, columns=['HPXPIXEL', 'GALDEPTH_Z', 'EBV'])
    indice = np.full(hp.nside2npix(nside), -1, int)
    indice[t['HPXPIXEL']] = np.arange(len(t))
    i = indice[hpix]
    if (i < 0).any():
        raise ValueError("Pixels fora do DR9. Forneça profundidade e ebv")
    # O logaritmo usado para obter magnitudes preserva os quantis.
    return t['GALDEPTH_Z'][i], t['EBV'][i]


def _distribuir(inverso, k, semente, mapas):
    """Minimiza de forma gulosa o desequilíbrio quadrático das marginais."""
    rng = np.random.default_rng(semente)
    tamanhos = np.bincount(inverso)
    perfis = [tamanhos[:, None]]
    for x in mapas:
        if np.shape(x) != inverso.shape or not np.isfinite(x).all():
            raise ValueError("Forneça mapas finitos alinhados a hpix")
        cortes = np.unique(np.quantile(x, np.arange(1, 10)/10))
        q = np.searchsorted(cortes, x)
        hist = np.bincount(10*inverso + q, minlength=10*len(tamanhos))
        perfis.append(hist.reshape(-1, 10))
    perfis = np.column_stack(perfis).astype(float)
    # Peso total de uma marginal uniforme comparável ao do tamanho.
    perfis[:, 1:] *= np.sqrt(10.)
    ordem = np.argsort(-np.linalg.norm(perfis, axis=1)*rng.uniform(.85, 1.15, len(perfis)))
    carga = np.zeros((k, perfis.shape[1]))
    grupos = np.empty(len(perfis), int)
    for i in ordem:
        # A parcela ||perfil||² do custo incremental é igual para todas as dobras.
        custo = carga @ perfis[i]
        j = rng.choice(np.flatnonzero(custo == custo.min()))
        grupos[i] = j
        carga[j] += perfis[i]
    return grupos


def blocos(hpix, nside_pai, k, semente, faixa=0, *, nside=256, profundidade=None, ebv=None):
    """Agrupa filhos por pai e equilibra tamanho, profundidade e E(B−V).

    Sem mapas explícitos usa GALDEPTH_Z e EBV do DR9. Sem faixa devolve
    apenas dobras. Para faixa > 0 devolve (dobras, exclusao) com forma
    de exclusao (k, N). Treino j = (dobras != j) & ~exclusao[j].
    A vizinhança atravessa buracos da máscara. O teste nunca é excluído.
    """
    _validar(hpix, k)
    h = np.asarray(hpix)
    if not (hp.isnsideok(nside, nest=True) and hp.isnsideok(nside_pai, nest=True)
            and nside_pai <= nside):
        raise ValueError("nside e nside_pai devem ser potências de 2 com nside_pai <= nside")
    if h.dtype.kind not in 'iu' or (h < 0).any() or (h >= hp.nside2npix(nside)).any():
        raise ValueError("Índice RING inválido")
    if not isinstance(faixa, (int, np.integer)) or faixa < 0:
        raise ValueError("faixa deve ser um inteiro não negativo")
    pais, inv = np.unique(hp.ring2nest(nside, h)//(nside//nside_pai)**2, return_inverse=True)
    if len(pais) < k:
        raise ValueError("Menos pixels-pai que dobras")
    if profundidade is None and ebv is None:
        profundidade, ebv = _mapas_dr9(h, nside)
    grupos = _distribuir(inv, k, semente, (profundidade, ebv))
    dobras = grupos[inv]
    if not faixa:
        return dobras
    exclusao = np.empty((k, len(h)), bool)
    for j in range(k):
        borda = pais[grupos == j]
        visitado = np.zeros(hp.nside2npix(nside_pai), bool)
        visitado[borda] = True
        for _ in range(faixa):
            viz = np.unique(hp.get_all_neighbours(nside_pai, borda, nest=True))
            viz = viz[viz >= 0]
            borda = viz[~visitado[viz]]
            visitado[borda] = True
            if not len(borda):
                break
        exclusao[j] = visitado[pais][inv] & (dobras != j)
    return dobras, exclusao
