"""Índice esparso de CCDs DECam por centro de pixel HEALPix RING."""

import gzip

import healpy as hp
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree


def ler_lotes(caminho, lote=65536):
    """Percorre uma vez a tabela binária fixa DR9, sem expandir 4 GB em RAM.

    Lê os campos brutos em big endian. O tipo lógico FITS é ASCII T/F.
    Só se aplica ao layout sem escalas e sem heap do catálogo DECam.
    """
    with gzip.open(caminho, 'rb') as f:
        primario = fits.Header.fromfile(f)
        hdr = fits.Header.fromfile(f)
        if (primario['NAXIS'] or hdr['XTENSION'] != 'BINTABLE' or hdr['PCOUNT']
                or any(k.startswith(('TZERO', 'TSCAL')) for k in hdr)):
            raise ValueError("Layout FITS incompatível")
        colunas = [fits.Column(name=hdr[f'TTYPE{i}'], format=hdr[f'TFORM{i}'])
                   for i in range(1, hdr['TFIELDS']+1)]
        dt = fits.ColDefs(colunas).dtype.newbyteorder('>')
        if dt.itemsize != hdr['NAXIS1']:
            raise ValueError("Tamanho de registro incompatível")
        for inicio in range(0, hdr['NAXIS2'], lote):
            n = min(lote, hdr['NAXIS2'] - inicio)
            dados = f.read(n*dt.itemsize)
            if len(dados) != n*dt.itemsize:
                raise EOFError("Catálogo incompleto")
            yield inicio, np.frombuffer(dados, dtype=dt)
        f.read()  # força a verificação CRC do gzip


def _cantos(a):
    """Vetores unitários nos quatro cantos. Sem anotação, usa WCS linear."""
    ra = np.column_stack([a[f'ra{i}'] for i in range(4)])
    dec = np.column_stack([a[f'dec{i}'] for i in range(4)])
    v = hp.ang2vec(ra.ravel(), dec.ravel(), lonlat=True).reshape(-1, 4, 3)
    falta = a['annotated'] != ord('T')
    if falta.any():
        b = a[falta]
        lon, lat = np.deg2rad(b['ra']), np.deg2rad(b['dec'])
        centro = hp.ang2vec(b['ra'], b['dec'], lonlat=True)
        leste = np.column_stack([-np.sin(lon), np.cos(lon), np.zeros_like(lat)])
        norte = np.cross(centro, leste)
        x = (b['width'][:, None]-1) * np.array([-.5, -.5, .5, .5])
        y = (b['height'][:, None]-1) * np.array([-.5, .5, .5, -.5])
        dx = np.deg2rad(b['cd1_1'][:, None]*x + b['cd1_2'][:, None]*y)
        dy = np.deg2rad(b['cd2_1'][:, None]*x + b['cd2_2'][:, None]*y)
        r = centro[:, None] + dx[..., None]*leste[:, None] + dy[..., None]*norte[:, None]
        v[falta] = r / np.linalg.norm(r, axis=2, keepdims=True)
    return v


def coberturas(arvore, cantos):
    """Pares (linha do pixel, linha do CCD) por inclusão do centro.

    Busca por corda na esfera 3D e teste dos quatro semiespaços do
    quadrilátero convexo de arcos de grandes círculos. Funciona em RA=0.
    Ignora a curvatura das bordas, máscaras internas e pixels só tangenciados.
    """
    centros = cantos.mean(axis=1)
    centros /= np.linalg.norm(centros, axis=1, keepdims=True)
    raios = np.linalg.norm(cantos-centros[:, None], axis=2).max(axis=1)
    if not np.all((raios > 0) & (raios < .02)):
        raise ValueError("Geometria de CCD inválida")
    candidatos = arvore.query_ball_point(centros, raios+1e-12)
    tamanhos = np.fromiter(map(len, candidatos), int, len(cantos))
    ccd = np.repeat(np.arange(len(cantos)), tamanhos)
    px = np.fromiter((p for lista in candidatos for p in lista), np.int32, len(ccd))
    normais = np.cross(cantos, np.roll(cantos, -1, axis=1))
    sentido = np.sign(np.einsum('ijk,ik->ij', normais, centros))
    proj = np.einsum('ijk,ik->ij', normais[ccd], arvore.data[px])
    dentro = np.all(proj*sentido[ccd] >= -1e-15, axis=1)
    return px[dentro], ccd[dentro]


TIPOS = np.dtype([
    ('linha_fits', 'i4'), ('expnum', 'i8'), ('ccdname', 'S3'), ('banda', 'S1'),
    ('fwhm', 'f4'), ('seeing', 'f4'), ('ccdskysb', 'f4'), ('ccdzpt', 'f4'),
    ('exptime', 'f4'), ('airmass', 'f4'), ('mjd_obs', 'f8'), ('galdepth', 'f4'),
    ('ccd_cuts', 'i8'), ('annotated', '?'),
])


def _compactar(a, linhas, inicio):
    """Guarda só CCDs com interseção e conserva a linha original (base 0)."""
    b = a[linhas]
    t = np.empty(len(b), dtype=TIPOS)
    for k in ('expnum', 'ccdname', 'fwhm', 'ccdskysb', 'ccdzpt', 'exptime',
              'airmass', 'mjd_obs', 'galdepth', 'ccd_cuts'):
        t[k] = b[k]
    t['linha_fits'] = inicio + linhas
    t['banda'] = b['filter']
    t['annotated'] = b['annotated'] == ord('T')
    t['seeing'] = b['fwhm'] * np.where(t['annotated'], b['pixscale_mean'], .262)
    for k in ('fwhm', 'seeing', 'ccdskysb', 'ccdzpt', 'exptime', 'airmass', 'mjd_obs', 'galdepth'):
        t[k][~np.isfinite(t[k]) | (t[k] <= 0)] = np.nan
    t['galdepth'][~t['annotated']] = np.nan
    return t


def montar(caminho, hpix, nside=256, lote=65536):
    """Devolve ptr, idx, tabela e número total de CCDs lidos."""
    arvore = cKDTree(np.column_stack(hp.pix2vec(nside, hpix)))
    pixels, indices, partes = [], [], []
    offset = 0
    for inicio, a in ler_lotes(caminho, lote):
        px, ccd = coberturas(arvore, _cantos(a))
        linhas, inverso = np.unique(ccd, return_inverse=True)
        partes.append(_compactar(a, linhas, inicio))
        indices.append((offset+inverso).astype('i4'))
        pixels.append(px)
        offset += len(linhas)
        total = inicio + len(a)
        if inicio % (20*lote) == 0:
            print(f'{total:,} CCDs lidos, {offset:,} com cobertura', flush=True)
    tabela = np.concatenate(partes)
    del partes
    px = np.concatenate(pixels)
    idx = np.concatenate(indices)
    ptr = np.r_[0, np.cumsum(np.bincount(px, minlength=len(hpix)), dtype=np.int64)]
    # Ordem por pixel e exposição. Em interseções repetidas, prioriza o CCD aceito.
    ordem = np.lexsort((tabela['ccd_cuts'][idx] != 0, tabela['expnum'][idx], px))
    return ptr, idx[ordem], tabela, total


def resumir(ptr, idx, tabela):
    """Conta visitas distintas por banda, incluindo rejeitadas no denominador.

    Quantis e desvio padrão populacional do MJD só usam visitas aceitas.
    Sem dados válidos, a estatística fica NaN e a contagem fica zero.
    """
    n = len(ptr)-1
    px = np.repeat(np.arange(n, dtype='i4'), np.diff(ptr))
    exp = tabela['expnum'][idx]
    unico = np.r_[True, (px[1:] != px[:-1]) | (exp[1:] != exp[:-1])] if len(px) else []
    px, idx = px[unico], idx[unico]
    saida = {}
    for banda in 'grz':
        sel = tabela['banda'][idx] == banda.encode()
        p = px[sel]
        visitas = tabela[idx[sel]]
        aceitas = visitas['ccd_cuts'] == 0
        num = np.bincount(p, minlength=n).astype('i4')
        boas = np.bincount(p[aceitas], minlength=n).astype('i4')
        frac = np.full(n, np.nan, dtype='f4')
        np.divide(num-boas, num, out=frac, where=num > 0)
        saida[f'n_exp_{banda}'] = num
        saida[f'n_aceitas_{banda}'] = boas
        saida[f'frac_ruins_{banda}'] = frac
        dados = pd.DataFrame({k: visitas[k][aceitas] for k in ('seeing', 'galdepth', 'mjd_obs')})
        grupos = dados.groupby(p[aceitas], sort=False)
        std = grupos['mjd_obs'].std(ddof=0)
        saida[f'sigma_mjd_{banda}'] = std.reindex(range(n)).to_numpy('f4')
        for k in ('seeing', 'galdepth'):
            q = grupos[k].quantile([.1, .5, .9]).unstack().reindex(index=range(n), columns=[.1, .5, .9])
            for quantil in (10, 50, 90):
                saida[f'{k}_q{quantil}_{banda}'] = q[quantil/100].to_numpy('f4')
    return saida
