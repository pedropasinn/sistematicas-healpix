"""Constrói CSR e resumos por pixel da máscara Main LRG do bin 1."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src.dados import carregar_tabela
from src.exposicoes import montar, resumir


def executar(args):
    d = carregar_tabela(bin=1)
    h = d['hpix']
    pasta = args.saida
    pasta.mkdir(parents=True, exist_ok=True)
    ptr, idx, tabela, total = montar(args.catalogo, h, d['nside'], args.lote)
    np.save(pasta/'ccds.npy', tabela, allow_pickle=False)
    np.savez_compressed(pasta/'csr.npz', hpix=h, ptr=ptr, idx=idx)
    res = resumir(ptr, idx, tabela)
    np.savez_compressed(pasta/'resumos.npz', hpix=h, **res)
    info = dict(catalogo=args.catalogo.name, nside=d['nside'], ordem='RING',
                pixels=len(h), com_ccd=int(np.count_nonzero(np.diff(ptr))), lidos=total,
                ccds=len(tabela), exposicoes=len(np.unique(tabela['expnum'])), pares=len(idx),
                sem_anotacao=int((~tabela['annotated']).sum()),
                geometria='Centro HEALPix no quadrilátero do CCD. Sem cantos, WCS linear local.',
                indice='ccds.npy[idx[ptr[i]:ptr[i+1]]] para hpix[i]. linha_fits começa em 0.',
                unidades=dict(fwhm='pixel', seeing='arcsec', ccdskysb='mag/arcsec²', ccdzpt='mag AB',
                              exptime='s', mjd_obs='dias', galdepth='mag AB a 5 sigma'),
                resumos='Uma visita por expnum e pixel. Ruim se ccd_cuts != 0, inclusive corte de profundidade. '
                        'Quantis e sigma_mjd (ddof=0) usam aceitas. NaN indica falta de medida.')
    for b in 'grz':
        info[b] = dict(visitas=int(res[f'n_exp_{b}'].sum()), aceitas=int(res[f'n_aceitas_{b}'].sum()),
                       pixels_aceitos=int((res[f'n_aceitas_{b}'] > 0).sum()))
    texto = json.dumps(info, indent=2, ensure_ascii=False)
    (pasta/'meta.json').write_text(texto+'\n')
    print(texto)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalogo', type=Path,
                        default=RAIZ/'dados/ccds/ccds-annotated-decam-dr9.fits.gz')
    parser.add_argument('--saida', type=Path, default=RAIZ/'saidas/exposicoes')
    parser.add_argument('--lote', type=int, default=65536)
    args = parser.parse_args()
    if args.lote < 1:
        parser.error("O tamanho do lote deve ser positivo")
    executar(args)
