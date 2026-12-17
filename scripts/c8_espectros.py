"""Liga TARGETID fotométrico ao ZCATALOG público. Nenhum corte em Z_SPEC."""
from c8_ambiente import OUT, CACHE
from src.dados import LRG, carregar_tabela
from pathlib import Path
import argparse
import fitsio
import healpy as hp
import numpy as np
import pandas as pd
import hashlib

URL='https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/zcatalog/v1/zpix-main-dark.fits'
SHA='da8cc3f8fd7e1c839c2cd6233c08cf4b5ccf1843e2d3a3847f81a5d62bb90a68'
CAT=LRG/'catalogs'


def alvos():
    t=carregar_tabela(1)
    rev=np.full(12*256**2,-1,dtype='i4')
    rev[t['hpix']]=np.arange(len(t['hpix']))
    reg=(t['regiao']=='decals').astype('i1')+2*(t['regiao']=='des').astype('i1')
    maps={k:t['s'][:,t['nomes'].index(k)].astype('f4') for k in ['estrelas','EBV','GALDEPTH_Z']}
    np.savez(CACHE/'mapas.npz',fpix=t['fpix'],hpix=t['hpix'],reg=reg,**maps)
    blocos=[]
    with fitsio.FITS(CAT/'dr9_lrg_pzbins.fits') as b, fitsio.FITS(CAT/'more/dr9_lrg_pz.fits') as z, fitsio.FITS(CAT/'more/dr9_lrg_photom.fits') as f:
        n=b[1].get_nrows()
        assert n==z[1].get_nrows()==f[1].get_nrows()
        for i in range(0,n,300000):
            sl=slice(i,min(i+300000,n))
            a=b[1][sl]
            sel=(a['pz_bin']>0)&(a['lrg_mask']==0)
            for k in 'GRZ':
                sel &= a['PIXEL_NOBS_'+k]>=2
            a=a[sel]
            loc=rev[hp.ang2pix(256,a['RA'],a['DEC'],lonlat=True)]
            m=loc>=0
            p=loc[m]
            a=a[m]
            r=z[1][sl][sel][m]
            q=f[1][sl][sel][m]
            np.testing.assert_array_equal(q['EBV'],a['EBV'])
            np.testing.assert_array_equal(r['Z_PHOT_MEDIAN'],a['Z_PHOT_MEDIAN'])
            flux=q['FIBERFLUX_Z']/q['MW_TRANSMISSION_Z']
            tipo=np.char.strip(q['TYPE'].astype('U4'))=='PSF'
            blocos.append(dict(id=a['TARGETID'].astype('i8'),pix=p,bin=a['pz_bin'].astype('i1'),
                fluxo=flux.astype('f4'),psf=tipo,photo=a['Z_PHOT_MEDIAN'].astype('f4'),
                spec=r['Z_SPEC'].astype('f4'),treino=r['TRAINING']))
    resumo=[]
    for k in range(1,5):
        a={key:np.concatenate([l[key][l['bin']==k] for l in blocos]) for key in blocos[0]}
        r=t if k==1 else carregar_tabela(k)
        np.testing.assert_array_equal(t['hpix'],r['hpix'])
        np.testing.assert_array_equal(np.bincount(a['pix'],minlength=len(rev[rev>=0])),r['n'])
        assert len(np.unique(a['id']))==len(a['id'])
        s=a['spec']
        bom=(s>0)&(s<1.48)&~a['treino']
        resumo.append(dict(bin=k,alvos=len(s),validos=int((s!=-99).sum()),
                 quase_zero=int((abs(s)<.01).sum()),sul=int((bom&(reg[a['pix']]!=0)).sum())))
        np.savez(CACHE/f'alvos{k}.npz',**a)
        print(resumo[-1],flush=True)
    pd.DataFrame(resumo).to_csv(OUT/'auditoria.csv',index=False)


def cruzar(fits):
    with fits.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==SHA
    campos=['TARGETID','DESI_TARGET','Z','SPECTYPE','ZWARN','COADD_FIBERSTATUS',
            'DELTACHI2','ZCAT_PRIMARY','TSNR2_LRG']
    with fitsio.FITS(fits) as z:
        f=z['ZCATALOG']
        rows=[]
        for i in range(0,f.get_nrows(),250000):
            a=f[campos][i:i+250000]
            # Main Survey, alvo primário LRG no bit zero. Manter falhas no denominador.
            rows.append(a[(a['DESI_TARGET']&1)>0])
    a=np.concatenate(rows)
    del rows
    a=a[np.argsort(a['TARGETID'])]
    ids=a['TARGETID']
    assert np.all(ids[1:]>ids[:-1])
    print(len(a),'LRGs main-dark únicos',flush=True)
    for k in range(1,5):
        with np.load(CACHE/f'alvos{k}.npz') as tab:
            alvo=tab['id']
        pos=np.minimum(np.searchsorted(ids,alvo),len(ids)-1)
        ok=ids[pos]==alvo
        am=a[pos[ok]]
        print(k,ok.sum(),np.unique(am['SPECTYPE'],return_counts=True),flush=True)
        np.savez(CACHE/f'rotulos{k}.npz',linhas=np.flatnonzero(ok),**{nome:am[nome] for nome in campos})
    (OUT/'checksum.txt').write_text(SHA+'  '+URL+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--alvos',action='store_true')
    p.add_argument('--fits',type=Path,default=CACHE/'dr1.fits')
    args=p.parse_args()
    if args.alvos:
        alvos()
    else:
        cruzar(args.fits)
