"""Controles independentes do amostrador. Nunca alimentam os ajustes."""
from c4_rodar import OUT
import argparse

import numpy as np
import pandas as pd
from scipy import sparse

from src.campo.dados import MOCKS, geometria, covariancias


def controles(ns, fim):
    d = geometria(ns)
    D = sparse.load_npz(OUT/f'ns{ns}'/'D.npz')
    q = sparse.triu(D.T@D).tocoo()
    c = covariancias(d['vet'], d['w'], d['cg'], np.c_[q.row, q.col])
    # Traço exato no suporte da precisão, sem aplicar aproximação de
    # Vecchia ao espectro gerador. Valida também a janela e a indexação.
    tot = (q.data*(1+(q.row!=q.col)))
    tr = tot@np.expm1(c)
    assert abs(tot@c/len(d['e'])-1.) < 1.e-8
    e = d['e']
    with np.load(MOCKS/'geometria.npz') as z:
        fp = z['fpix']
    area = np.bincount(d['inv'], fp)
    def reduzir(v):
        return np.bincount(d['inv'], v*fp)/area

    def amplitude(x):
        return np.sum((D@x)**2)/tr
    def estimador(n, base, media):
        # E[(n/μ−m)(n/μ−m)ᵀ−diag(n/μ²)] = covariância do contraste
        # para média correta e exposição fixa. Aqui m é a média adimensional.
        return amplitude(n/base-media) - diag@(n/base**2)/tr
    diag = np.asarray(D.power(2).sum(axis=0)).ravel()
    linhas = []
    for i in range(fim):
        with np.load(MOCKS/f'mock_{i:04d}.npz') as arq:
            delta = reduzir(arq['delta'])
            limpa = d['n'][:,i,0]
            aditiva = d['n'][:,i,2]
            fad = .97+.03*d['g']
            # Em NSIDE 64 e 128 todos os filhos compartilham a mesma densidade Gaia.
            np.testing.assert_allclose(reduzir(arq['F_aditiva']), fad, atol=2e-7)
            linhas.append(dict(ns=ns, i=i, latente=amplitude(delta),
                limpo=estimador(limpa,e,1.),
                media_corrigida=estimador(aditiva,e,fad),
                oraculo=estimador(aditiva,e,fad)/.97**2))
    r = pd.DataFrame(linhas)
    r.to_csv(OUT/f'controle{ns}.csv', index=False)
    print('NSIDE',ns, 'traço', tr,'céus',len(r))
    for k in ('latente','limpo','media_corrigida','oraculo'):
        dif = r[k]-r.limpo
        print(k, r[k].mean(), r[k].sem(), 'diferença pareada', dif.mean(), dif.sem())


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ns', type=int, default=64)
    p.add_argument('--fim', type=int, default=50)
    a = p.parse_args()
    controles(a.ns, a.fim)
