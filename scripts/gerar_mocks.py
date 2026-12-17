"""Gera e valida o lote. Na raiz, python scripts/gerar_mocks.py --quantidade 50."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
os.environ.setdefault('OMP_NUM_THREADS', '3')
os.environ.setdefault('MPLBACKEND', 'Agg')

import camb
import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

from src import espectro, mocks

BASE = RAIZ / 'dados/lrg_xcorr'
NZ = BASE / 'redshift_dist/main_lrg_pz_dndz_iron_v0.4_dz_0.02.txt'
GAIA = BASE / 'misc/pixweight-dr7.1-0.22.0_stardens_64_ring.fits'


def atributos(d):
    t = fits.getdata(BASE/'misc/imaging_systematics_maps_and_weights_256.fits')
    linha = np.full(hp.nside2npix(256), -1, dtype=int)
    linha[t['HPXPIXEL']] = np.arange(len(t))
    i = linha[d['hpix']]
    if (i < 0).any():
        raise ValueError("Pixels fora do mapa de imageamento")
    prof = 22.5 - 2.5*np.log10(5/np.sqrt(t['GALDEPTH_Z'][i]))
    return prof, t['PSFSIZE_Z'][i], t['EBV'][i]


def carregar_tabela(bin, nside):
    if (RAIZ/'src/dados.py').exists():
        from src.dados import carregar_tabela as carregar
        return carregar(bin=bin, nside=nside)
    t = fits.getdata(BASE/f'misc/imaging_systematics_maps_and_weights_{nside}.fits')
    nomes = ['EBV', 'GALDEPTH_G', 'GALDEPTH_R', 'GALDEPTH_Z',
             'PSFSIZE_G', 'PSFSIZE_R', 'PSFSIZE_Z', 'PSFDEPTH_W1']
    ok = t['FRACAREA'] >= .5
    s = np.column_stack([t[k][ok] for k in nomes])
    return dict(hpix=t['HPXPIXEL'][ok], n=t[f'main_bin_{bin}_nobj'][ok],
                fpix=t['FRACAREA'][ok], nomes=nomes, s=s, nside=nside,
                area_pix_deg2=hp.nside2pixarea(nside, degrees=True))


def preparar(d, b, fnl):
    nz = np.genfromtxt(NZ, names=True)
    z = .5 * (nz['zmin'] + nz['zmax'])
    teo = mocks.teoria(z, nz['bin_1_combined'], d['nside'], b, fnl)
    cg, rec = mocks.espectro_gaussiano(teo['cl_pix'])
    teo.update(cl_gauss=cg, cl_recuperado=rec)
    gaia = fits.getdata(GAIA)
    estrelas = np.empty(hp.nside2npix(64))
    estrelas[gaia['HPXPIXEL']] = gaia['STARDENS']
    h = d['hpix']
    local, halo = mocks.mapas_estelares(h, d['nside'], estrelas)
    norte = mocks.norte_dr9(h, d['nside'])
    f, beta = mocks.contaminacoes(d['n'], d['fpix'], d['s'], *atributos(d), local, halo, norte)
    return teo, f, beta


def figura_cl(pasta, cls, teoria):
    """Compara médias por banda. Barras = erro padrão entre céus independentes."""
    bordas = np.array([2, 5, 10, 16, 25, 40, 65, 100, 150, 210, 280, 360, 440, 501])
    l, alvo = espectro.binar(teoria, bordas)
    medidas = np.array([espectro.binar(c, bordas)[1] for c in cls])
    media = medidas.mean(axis=0)
    erro = medidas.std(axis=0, ddof=1)/np.sqrt(len(cls)) if len(cls)>1 else np.zeros_like(media)
    np.savetxt(pasta/'bandas.csv', np.c_[bordas[:-1], bordas[1:]-1, alvo, media, erro, media/alvo],
               delimiter=',', header='lmin,lmax,teoria,media,erro_media,razao', comments='')
    fig, (ax, res) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, height_ratios=[2, 1],
                                  layout='constrained')
    ax.set_title(f'LRG • bin 1   |   {len(cls)} céus limpos', loc='left', weight='bold')
    ax.plot(l, alvo, color='#bf542c', label='CAMB com janela de pixel')
    ax.errorbar(l, media, yerr=erro, fmt='o', ms=4, color='#175277',
                label='Pseudoespectro após subtração do ruído')
    ax.set(yscale='log', ylabel=r'$C_\ell$')
    ax.legend(frameon=False)
    res.axhline(1, color='#bf542c')
    res.errorbar(l, media/alvo, yerr=erro/alvo, fmt='o', ms=4, color='#175277')
    res.set(xscale='log', ylabel='Média / teoria', xlabel=r'Multipolo $\ell$')
    for a in (ax, res):
        a.grid(alpha=.18)
    fig.savefig(pasta/'cl_limpo.png', dpi=165)
    plt.close(fig)


def figuras_densidade(pasta, d, acumulado, fatores):
    """Usa os mesmos intervalos de cada mapa para dados simulados e verdade."""
    fpix = d['fpix']
    grupos = []
    for x in d['s'].T:
        q = np.unique(np.quantile(x, np.linspace(0., 1., 11)))
        j = np.searchsorted(q[1:-1], x, side='right')
        area = np.bincount(j, fpix)
        ok = area > 0
        grupos.append((j, area, ok, np.bincount(j, x*fpix)[ok]/area[ok]))
    rms = {}
    for nome, f in fatores.items():
        cont = acumulado[nome]
        rel = cont / (cont.sum()/fpix.sum())
        linhas = (len(grupos)+2)//3
        fig, axes = plt.subplots(linhas, 3, figsize=(11, 2.2*linhas+.7), layout='constrained',
                                 squeeze=False)
        fig.suptitle(f'LRG • bin 1   |   {nome.replace("_", " ")}   |   densidade relativa',
                     weight='bold')
        desvios = []
        for ax, rotulo, (j, area, ok, x) in zip(axes.flat, d['nomes'], grupos):
            y = np.bincount(j, rel)[ok]/area[ok]
            alvo = np.bincount(j, f*fpix)[ok]/area[ok]
            desvios.extend(y-alvo)
            ax.axhline(1, color='0.75', ls='--')
            ax.plot(x, alvo, color='#bf542c', label='Injeção')
            ax.plot(x, y, 'o', ms=4, color='#175277', label='Média simulada')
            ax.set_title(rotulo, fontsize=10, loc='left')
            ax.grid(alpha=.16)
            ax.tick_params(labelsize=8)
        axes.flat[0].legend(fontsize=8, frameon=False)
        for ax in list(axes.flat)[len(grupos):]:
            ax.remove()
        fig.savefig(pasta/f'densidade_{nome}.png', dpi=140)
        plt.close(fig)
        rms[nome] = float(np.sqrt(np.mean(np.square(desvios))))
    return rms


def hash_arrays(*vetores):
    h = hashlib.sha256()
    for v in vetores:
        h.update(np.ascontiguousarray(v))
    return h.hexdigest()


def executar(args):
    pasta, figs = args.saida, args.figuras
    pasta.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    d = carregar_tabela(bin=1, nside=256)
    h, fp, nside = d['hpix'], np.asarray(d['fpix'], float), d['nside']
    nbar = d['n'].sum()/fp.sum()
    teo, fatores, beta = preparar(d, args.b, args.fnl)
    sementes = range(args.inicio, args.inicio+args.quantidade)
    config = dict(bin=1, nside=nside, ordem='RING', npix=len(h), nbar_por_pixel=nbar,
                  area_deg2=fp.sum()*d['area_pix_deg2'], fsky2=fp@fp/hp.nside2npix(nside),
                  b=args.b, fnl=args.fnl, planck18=mocks.PLANCK18, nz=NZ.name,
                  coluna='bin_1_combined', z_medio=teo['z_medio'], sigma_z=.02,
                  mapas=list(d['nomes']), beta_padronizado=beta.tolist(),
                  familias=list(fatores), fracao_espuria=mocks.FRACAO_ESPURIA,
                  sha256_hpix_fpix=hash_arrays(h, fp),
                  sha256_modelo=hash_arrays(teo['cl_gauss'], *fatores.values()),
                  versoes=dict(numpy=np.__version__, camb=camb.__version__, healpy=hp.__version__))
    meta = pasta/'meta.json'
    nomes = {f'mock_{i:04d}.npz' for i in sementes}
    if any(p.name not in nomes for p in pasta.glob('mock_*.npz')):
        raise ValueError("O lote existente contém outras sementes. Escolha outra --saida")
    if meta.exists():
        anterior = json.loads(meta.read_text())
        if anterior['config'] != config:
            raise ValueError("Configuração diferente. Escolha outra --saida")
    elif any(pasta.glob('mock_*.npz')):
        raise ValueError("Mocks sem metadados. Escolha outra --saida")
    dados_meta = dict(config=config, sementes=list(sementes), completo=False)
    meta.write_text(json.dumps(dados_meta, indent=2))
    np.savez(pasta/'geometria.npz', hpix=h, fpix=fp, **teo)
    cls = []
    somas = {k: np.zeros(len(h)) for k in fatores}
    totais = []
    for i in sementes:
        arq = pasta/f'mock_{i:04d}.npz'
        if arq.exists():
            with np.load(arq) as z:
                m = {k: z[k] for k in z.files if k.startswith('n_')}
        else:
            m = mocks.simular(h, fp, nside, nbar, teo['cl_gauss'], fatores, i)
            parcial = arq.with_suffix('.parcial.npz')
            np.savez_compressed(parcial, **m)
            parcial.replace(arq)
        n = m['n_limpo']
        totais.append(n.sum())
        cl = espectro.pseudo_cl(nside, h, espectro.sobredensidade(n, fp), fp, lmax=500)
        cls.append(cl - espectro.ruido_poisson(n, fp, nside))
        for k in fatores:
            somas[k] += m['n_'+k]
        if len(cls) % 10 == 0 or len(cls) == len(sementes):
            print(f'{len(cls)}/{len(sementes)} céus processados', flush=True)
    figura_cl(figs, cls, teo['cl_pix'])
    rms = figuras_densidade(figs, d, somas, fatores)
    dados_meta.update(completo=True, rms_densidade=rms, nbar_limpo=np.mean(totais)/fp.sum())
    meta.write_text(json.dumps(dados_meta, indent=2))
    print('RMS das diferenças de densidade relativa', rms)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quantidade', type=int, default=50)
    parser.add_argument('--inicio', type=int, default=0)
    parser.add_argument('--b', type=float, default=2.)
    parser.add_argument('--fnl', type=float, default=0.)
    parser.add_argument('--saida', type=Path, default=RAIZ/'saidas/mocks/bin1')
    parser.add_argument('--figuras', type=Path, default=RAIZ/'saidas/figuras/mocks')
    args = parser.parse_args()
    if args.quantidade < 1 or args.inicio < 0:
        parser.error("Use quantidade positiva e início não negativo")
    executar(args)
