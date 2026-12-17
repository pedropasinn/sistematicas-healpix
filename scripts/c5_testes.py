"""Testes numéricos na raiz, com os dados e os resultados locais de c5_validar."""
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from c5_ambiente import OUT
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from src.simtreino import modelo as M
from src.simtreino.entrada import entrada
from src.simtreino.medidas import amplitude, adversario
import c5_treinar_colab as treino


class Testes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pasta = OUT/"principal/ns64"
        cls.t, cls.r = entrada(OUT, 64)
        with np.load(cls.pasta/"contexto.npz") as z:
            cls.q, cls.w = z["q"], z["w"]
        with np.load(cls.pasta/"largo.npz") as z:
            cls.mod = dict(z)

    def test_ortogonal(self):
        f = adversario(self.r, self.q, self.w)
        self.assertAlmostEqual(self.w@f, 1.)
        self.assertAlmostEqual(self.w@(f-1)**2, .05**2)
        p, _, ativo, _ = M.prever(self.w*f, self.w, self.q, self.mod)
        self.assertFalse(ativo[0])
        np.testing.assert_allclose(p, 1.)

    def test_conjunto(self):
        # Testar também uma direção de pequena variância do dicionário.
        x = np.array([M.padronizar(self.r["s"][:, 0], self.w), self.q[:, 0]])
        n = self.w*(1+.08*x.clip(-3, 3))
        p, escore, ativo, _ = M.prever(n, self.w, self.q, self.mod)
        self.assertTrue(ativo[0])  # EBV
        i = np.random.default_rng(21).permutation(len(n[0]))
        perm, score, on, _ = M.prever(53*n[:, i], self.w[i], self.q[i], self.mod)
        np.testing.assert_allclose(score, escore, atol=1.e-10)
        np.testing.assert_array_equal(on, ativo)
        np.testing.assert_allclose(perm, p[:, i], atol=1.e-11)
        np.testing.assert_allclose(p@self.w, 1.)
        self.assertTrue((p > 0).all())

    def test_evidencia(self):
        s = np.array([[[2., .3], [.3, 1.]], [[1., .6], [.6, 1.]]])
        n = np.eye(2)
        mod = M.ajustar(np.array([n, s[0], n, s[1], n]), 1, 1, [0, 1])
        c = np.array([[.5, .7], [2., -3.]])
        l, escore = M.evidencia(c, mod)
        esperado = np.column_stack([multivariate_normal.logpdf(c, cov=n+x)
                                    - multivariate_normal.logpdf(c, cov=n) for x in s])
        np.testing.assert_allclose(l, esperado, atol=1.e-12)
        np.testing.assert_allclose(escore, logsumexp(esperado, axis=1)-np.log(2))

    def test_poisson(self):
        # Esperança sobre Poisson para um único pixel com contraste conhecido.
        from scipy.stats import poisson
        e, f, delta = 7., 1.2, .25
        n = np.arange(100)
        a = [amplitude(j, e, f, e**2) for j in n]
        self.assertAlmostEqual(poisson.pmf(n, e*f*(1+delta))@a, delta**2)

    def test_lote(self):
        t = pd.read_csv(self.pasta/"ceus.csv")
        b = pd.read_csv(self.pasta/"bandas.csv")
        self.assertEqual(len(t), 50*(5+6*6)+10*5)
        self.assertEqual(len(b), 6*len(t))
        self.assertFalse(b.duplicated(["familia","metodo","i","ell"]).any())
        self.assertTrue(np.isfinite(b[["auto","cross","verdade"]]).all().all())
        self.assertTrue((t[t.metodo == "oraculo"].rms == 0).all())
        # Números publicados da tabela do piloto, em décimos de ponto percentual.
        for metodo, ref in (("bruto", [93.6, 100.0]), ("bloco8", [86.6, 100.3])):
            g = b[(b.familia == "gauss") & (b.metodo == metodo)].groupby("ell").mean(numeric_only=True)
            np.testing.assert_allclose((100*g.auto/g.verdade).loc[[2,80]], ref, atol=.05)

    def test_retomada(self):
        import torch
        args = Namespace(ns=64, dispositivo="cpu", treino=64, calibracao=32, repeticoes=1,
                         nome="retomada", parar_apos=32)
        with TemporaryDirectory(dir=OUT) as sub, patch.object(treino, "OUT", OUT/sub), \
                patch.object(torch, "set_num_interop_threads"), redirect_stdout(StringIO()):
            treino.treinar(args)
            args.parar_apos = None
            treino.treinar(args)
            args.nome = "continuo"
            treino.treinar(args)
            for arq in ("estreito.npz", "largo.npz", "checkpoint.npz"):
                with np.load(OUT/sub/"retomada/ns64"/arq) as a, np.load(OUT/sub/"continuo/ns64"/arq) as b:
                    for k in a.files:
                        np.testing.assert_array_equal(a[k], b[k])


if __name__ == "__main__":
    unittest.main(verbosity=2)
