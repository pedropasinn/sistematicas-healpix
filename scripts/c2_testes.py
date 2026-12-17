"""Verificações independentes das aproximações numéricas do Codex 2."""
import unittest

from c2_vazamento import V

import healpy as hp
import numpy as np
from scipy.linalg import null_space

from src import conjunta_linear as C


class Testes(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(293)
        n = 500
        self.t = t = dict(nside=32, hpix=self.rng.choice(12*32**2, n, replace=False),
                          fpix=self.rng.uniform(.2, 1., n), s=self.rng.normal(size=(n, 3)),
                          nomes=list("abc"), n=self.rng.poisson(8, n))
        self.r = V.rebaixar(t, 8)

    def test_agregacao(self):
        t, r = self.t, self.r
        self.assertEqual(t["n"].sum(), r["n"].sum())
        np.testing.assert_allclose(t["fpix"].sum(), r["fpix"].sum()*16)
        np.testing.assert_allclose(t["fpix"]@t["s"], (r["fpix"]*16)@r["s"])

    def test_separacao(self):
        d = V.dobras(self.t, 4)
        for pai in np.unique(V.pais(self.t["hpix"], 32, 4)):
            self.assertEqual(len(set(d[V.pais(self.t["hpix"], 32, 4) == pai])), 1)

    def test_operador(self):
        t, r = self.t, self.r
        d = V.dobras(t, 8)
        u, v = V.operador(t, d)
        y = self.rng.normal(size=len(t["n"]))
        H = u@v.T
        def pred(h):
            return V.prever(t, t["fpix"]*(1+h*y), "linear", d, False)
        np.testing.assert_allclose(H@y, (pred(1e-5)-pred(-1e-5))/2e-5, atol=1e-9)
        S = np.diag(y**2)
        B = np.eye(len(y))-H
        np.testing.assert_allclose(S+V.diferenca_cov(S, u, v), B@S@B.T, atol=1e-12)

    def test_covariancia(self):
        # Somatório exato dos filhos em pares próximos, incluindo diagonais.
        t = self.t
        r = V.rebaixar(t, 16)
        cl = np.exp(-np.arange(40)/8)
        S = C.sinal(t, r, cl, raio=8.)
        xyz = np.array(hp.pix2vec(32, t["hpix"]))
        coef = cl*(2*np.arange(len(cl))+1)/(4*np.pi)
        K = np.polynomial.legendre.legval(xyz.T@xyz, coef)
        M = np.eye(len(S))[r["inv"]].T*t["fpix"]
        M /= M.sum(axis=1)[:, None]
        c = M@xyz.T
        c /= np.linalg.norm(c, axis=1)[:, None]
        perto = (c@c.T) > np.cos(np.deg2rad(7.99))
        np.testing.assert_allclose(S[perto], (M@K@M.T)[perto], rtol=1e-5, atol=1e-6)

    def test_likelihood(self):
        # Comparação direta com verossimilhança no complemento ortogonal
        # dos modos livres, sem usar Woodbury nem a base generalizada.
        n = 70
        X = self.rng.normal(size=(n, 5))
        X[:, 0] = 1
        ruido = self.rng.uniform(.04, 1., n)
        F = self.rng.normal(size=(n, n))
        S = F@F.T/n
        Y = self.rng.normal(size=(n, 4))
        grade = np.linspace(.1, 1.9, 12)
        d, w = C.diagonalizar(S.copy(order="F"), ruido)
        casos = dict(sem=([0], [0]), livre=(np.arange(5), np.zeros(5)),
                     prior=([0, 2, 4], [0., 10., 5.]))
        curvas = C.curvas(d, w@X, w@Y, casos, grade)
        for nome, (ix, prec) in casos.items():
            plano = np.asarray(prec) == 0
            z = X[:, ix]
            Q = null_space(z[:, plano].T)
            N = np.diag(ruido)+(z[:, ~plano]/np.asarray(prec)[~plano])@z[:, ~plano].T
            y = Q.T@Y
            vals = []
            for a in grade:
                B = Q.T@(a*S+N)@Q
                vals.append(np.linalg.slogdet(B)[1]+(y*np.linalg.solve(B, y)).sum(0))
            np.testing.assert_allclose(curvas[nome]-curvas[nome][0],
                                       np.array(vals)-vals[0], atol=1e-10, rtol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
