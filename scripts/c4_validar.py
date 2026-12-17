"""Valida o conjunto local completo, inclusive mapas reconstruídos e IDs."""
from c4_rodar import OUT, FAMILIAS
from src.campo import carregar_campo
from src.campo.posterior import Modelo
from src.campo.metricas import integrar
from src.campo.dados import MOCKS
import numpy as np
import pandas as pd


def validar(ns, fim):
    df = pd.read_csv(OUT/'ceus.csv')
    df = df[df.ns==ns]
    m = Modelo(ns,'restrito')
    assert len(m.h)==len(np.unique(m.h))
    with np.load(MOCKS/'geometria.npz') as arq:
        np.testing.assert_array_equal(np.unique(arq['hpix']), np.sort(arq['hpix']))
    esperados = [('principal','referencia','limpo')]
    esperados += [('principal','restrito',fam) for fam in FAMILIAS]
    if ns == 64:
        esperados.extend([(tag,'livre','aditiva') for tag in ['variancia','sobreposicao']])
    for tag,modelo,fam in esperados:
        tab = df[(df.nome==tag)&(df.modelo==modelo)&(df.familia==fam)]
        assert sorted(tab.i)==list(range(fim)), (ns,tag,modelo,fam,len(tab))
        assert (tab.n == (256 if ns==64 else 160)).all()
        assert ((tab.lo<tab.A)&(tab.hi>tab.A)).all()
        assert (tab.zmin>10).all()
        for i in range(fim):
            obj = carregar_campo(ns,fam,i,modelo,tag)
            np.testing.assert_array_equal(obj['hpix'],m.h)
            assert all(np.isfinite(v).all() for v in obj.values())
            assert np.all((obj['pureza']>0)&(obj['pureza']<=1))
            assert (obj['delta']>-1).all()
            np.testing.assert_allclose(m.area@obj['F'],1.,atol=1e-12)
    pasta = OUT/'principal'/f'ns{ns}'/'restrito'
    with np.load(pasta/'aditiva_00_03.npz') as arq:
        tr = arq['tr'][int(arq['aquecer']):]
        for i in range(4):
            a = integrar(m,tr[:,2,i],tr[:,1,i],passo=.00025)
            b = integrar(m,tr[:,2,i],tr[:,1,i],passo=.0000625)
            for k in ['A','lo','hi']:
                assert abs(a[k]-b[k])<3e-6
    print('NSIDE', ns, len(esperados)*fim, 'ajustes e mapas conferidos, quadratura OK')


if __name__=='__main__':
    validar(64,50)
    validar(128,32)
