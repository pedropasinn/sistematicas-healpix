import unittest

import healpy as hp
import numpy as np
from scipy.spatial import cKDTree

from src.exposicoes import TIPOS, coberturas, resumir


class Exposicoes(unittest.TestCase):
    def test_meridiano_e_orientacao(self):
        cantos = hp.ang2vec([359.8, 359.8, .2, .2], [-.1, .1, .1, -.1], lonlat=True)
        arvore = cKDTree(hp.ang2vec([0., 359.9, .21, 0.], [0., .05, 0., .11], lonlat=True))
        px, ccd = coberturas(arvore, np.stack([cantos, cantos[::-1]]))
        self.assertEqual(set(zip(px, ccd)), {(0, 0), (0, 1), (1, 0), (1, 1)})

    def test_visita_unica_rejeicao_e_ausencia(self):
        t = np.zeros(4, dtype=TIPOS)
        t['expnum'] = [1, 1, 2, 3]
        t['banda'] = b'g'
        t['ccd_cuts'] = [0, 1, 0, 1]
        t['seeing'] = [1., 10., 2., 10.]
        t['mjd_obs'] = [51000., 51000., 51004., 51006.]
        r = resumir(np.array([0, 4, 4]), np.arange(4), t)
        np.testing.assert_array_equal(r['n_exp_g'], [3, 0])
        np.testing.assert_array_equal(r['n_aceitas_g'], [2, 0])
        np.testing.assert_allclose(r['frac_ruins_g'], [1/3, np.nan])
        np.testing.assert_allclose(r['sigma_mjd_g'], [2., np.nan])
        np.testing.assert_allclose(r['seeing_q50_g'], [1.5, np.nan])
        self.assertTrue(np.isnan(r['galdepth_q90_z']).all())
