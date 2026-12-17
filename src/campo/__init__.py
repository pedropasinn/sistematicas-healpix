"""Produtos da rodada 4. Índices HEALPix RING em ordem de pais NESTED."""

from pathlib import Path
import numpy as np


def carregar_campo(ns, familia, semente, modelo='restrito', nome='principal'):
    """Lê médias posteriores para um céu. Não usa contagens ou a verdade.

    F é a resposta de galáxias normalizada em área. 'intrusos' e 'galaxias'
    são intensidades médias sem clustering em unidades da taxa de referência.
    'pureza' é a razão dessas médias em cada pixel. O produto das médias de
    F e 1+δ não inclui a covariância posterior entre ambos.
    """
    pasta = Path(__file__).resolve().parents[2]/'saidas/c4'
    with np.load(pasta/f'ns{ns}'/'dados.npz') as z:
        hpix, e = z['h'], z['e']
    for arquivo in sorted((pasta/nome/f'ns{ns}'/modelo).glob(f'{familia}_??_??.npz')):
        with np.load(arquivo) as z:
            i = np.flatnonzero(z['ids']==semente)
            if len(i):
                delta, gal, intr = z['mapas'][:,:,i[0]].astype(float)
                return dict(hpix=hpix, delta=delta, F=gal/np.average(gal,weights=e),
                            intrusos=intr, galaxias=gal, pureza=gal/(gal+intr))
    raise FileNotFoundError(f'Sem ajuste para {ns}, {nome}, {modelo}, {familia}, {semente}')
