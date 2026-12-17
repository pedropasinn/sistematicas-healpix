import unittest

import healpy as hp
import numpy as np

from src.dobras import aleatorias, blocos, regioes


class Dobras(unittest.TestCase):
    def setUp(self):
        self.h = np.arange(hp.nside2npix(16))
        self.pais = hp.ring2nest(16, self.h)//16
        self.mapas = dict(nside=16, profundidade=self.pais % 7, ebv=self.pais % 5)

    def test_aleatorias(self):
        a = aleatorias(self.h, 5, 42)
        np.testing.assert_array_equal(a, aleatorias(self.h, 5, 42))
        self.assertFalse(np.array_equal(a, aleatorias(self.h, 5, 43)))
        self.assertEqual(np.ptp(np.bincount(a)), 1)

    def test_regioes(self):
        r = np.array(['norte', 'des', 'decals'])[self.h % 3]
        d = regioes(self.h, r)
        np.testing.assert_array_equal(np.unique(r)[d], r)

    def test_pai_indivisivel_e_faixa(self):
        d, ex = blocos(self.h, 4, 5, 12, faixa=1, **self.mapas)
        np.testing.assert_array_equal(d, blocos(self.h, 4, 5, 12, **self.mapas))
        self.assertLessEqual(np.ptp(np.bincount(d)), 32)
        for j in range(5):
            pais = np.unique(self.pais[d == j])
            np.testing.assert_array_equal(d == j, np.isin(self.pais, pais))
            viz = hp.get_all_neighbours(4, pais, nest=True)
            np.testing.assert_array_equal(ex[j], np.isin(self.pais, viz) & (d != j))
            self.assertTrue(np.any(~ex[j] & (d != j)))

    def test_dois_aneis_com_buraco(self):
        h = self.h[self.pais % 3 != 0]
        d, ex = blocos(h, 4, 8, 1, faixa=2, nside=16, profundidade=h, ebv=h)
        pais = hp.ang2pix(4, *hp.pix2ang(16, h))
        viz = hp.get_all_neighbours(4, np.unique(pais[d == 0]))
        anel = hp.get_all_neighbours(4, np.unique(viz[viz >= 0]))
        uniao = np.union1d(viz, anel)
        np.testing.assert_array_equal(ex[0], np.isin(pais, uniao) & (d != 0))

    def test_invalidos(self):
        with self.assertRaises(ValueError):
            blocos(self.h, 1, 13, 3, **self.mapas)
        with self.assertRaises(ValueError):
            regioes(self.h, ['norte'])
        with self.assertRaises(ValueError):
            aleatorias(self.h, 1, 1)
