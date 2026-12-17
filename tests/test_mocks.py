import unittest
from unittest.mock import patch

import healpy as hp
import numpy as np

from src import mocks


class Mocks(unittest.TestCase):
    def test_inversao_lognormal_e_reprodutibilidade(self):
        alvo = np.r_[0., 0., np.full(46, .0002)]
        cg, volta = mocks.espectro_gaussiano(alvo)
        np.testing.assert_allclose(alvo[2:], volta[2:], rtol=.003)
        h = np.arange(hp.nside2npix(16))
        fp = np.linspace(.2, 1., len(h))
        args = (h, fp, 16, 4.3, cg, {'nula': np.ones(len(h))}, 13)
        a, b = mocks.simular(*args), mocks.simular(*args)
        self.assertTrue((a['delta'] > -1).all())
        np.testing.assert_array_equal(a['n_limpo'], a['n_nula'])
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])

    def test_normalizacao_e_regressao(self):
        x = np.linspace(-1, 1, 300)
        f = .7 + .2*x
        n = 10*f*(1+.1*x)
        fatores, _ = mocks.contaminacoes(n, f, x[:, None], x, x, x, 2+x, x, x>0)
        self.assertEqual(len(fatores), 5)
        for a in fatores.values():
            self.assertTrue((a > 0).all())
            self.assertAlmostEqual(np.average(a, weights=f), 1.)
        np.testing.assert_allclose(fatores['linear'], n/f/(n.sum()/f.sum()))

    def test_estrelas_independentes_do_campo(self):
        h = np.arange(10000)
        f = np.ones(len(h))
        with patch.object(mocks, 'campo_lognormal', return_value=f*-.99):
            m = mocks.simular(h, f, 32, 100., None, {'aditiva': f}, 9)
        # Com apenas 1% da população local, as estrelas ainda somam 3 por pixel.
        self.assertAlmostEqual(m['n_limpo'].mean(), 1., delta=.05)
        self.assertAlmostEqual(m['n_aditiva'].mean(), 3.97, delta=.1)
