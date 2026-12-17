"""Executar após c10_detector e c10_lote."""
import unittest
from c10_ambiente import OUT,RAIZ

import numpy as np
import pandas as pd

from src.transferencia import resposta as R,lote as L,detector as D


class Testes(unittest.TestCase):
    def test_diagonal(self):
        rng = np.random.default_rng(778)
        x = rng.normal(5,1,(80,12))
        y = x*np.linspace(.2,1.8,12)
        fit = R.ajustar(x,y,np.ones((1,80))/80)
        for modo in ("diagonal","afim"):
            np.testing.assert_allclose(R.recuperar(y,fit,modo)[0],x,rtol=1.e-10)

    def test_amostras(self):
        a = pd.read_csv(OUT/"manifesto.csv")
        self.assertFalse(a.duplicated(["i","familia","metodo","geom"]).any())
        self.assertTrue((a.cal==a.i.isin(L.CAL)).all())
        for _,g in a[a.metodo!="boost"].groupby(["familia","metodo","geom"]):
            self.assertEqual((len(g),int(g.cal.sum())),(160,80))
        b = pd.read_csv(OUT/"teste_ceus.csv")
        self.assertFalse(b.i.isin(L.CAL).any())
        self.assertTrue((b[b.familia=="limpo"].limpo==b[b.familia=="limpo"].oraculo).all())

    def test_escore(self):
        # Var(s) = número de modos reais/2 sob o modelo.
        a = np.array([L.escore(i,299) for i in range(512)])
        v = np.diff(L.B**2)/2
        self.assertTrue((abs(a.mean(0)) < 5*np.sqrt(v/len(a))).all())
        self.assertTrue((abs(a.var(0)/v-1)<.25).all())

    def test_complemento(self):
        rng = np.random.default_rng(445)
        q = rng.normal(size=(160,3))
        e = rng.uniform(10,30,160)
        teste = np.arange(160)%5==1
        a = e*~teste
        a /= a.sum()
        q -= a@q
        lam,u = np.linalg.eigh(q.T@(a[:,None]*q))
        d = np.c_[a,(q@u)*a[:,None]/lam]/e[:,None]
        z = rng.normal(size=(160,6))
        t,_ = D.residuos(d,e,z)
        self.assertTrue((t[teste]==0).all())
        np.testing.assert_allclose(np.c_[np.ones(160),q].T@(a[:,None]*t),0,atol=1.e-11)
        n = rng.poisson(e,size=(100,160)).astype(np.float32)
        v = D.medir(n,z,[0,2,6],d,e,80)
        n[:,teste] *= 100
        vp = D.medir(n,z,[0,2,6],d,e,80)
        for x,y in zip(v,vp):
            np.testing.assert_array_equal(x,y)

    def test_direcoes(self):
        a = pd.read_csv(OUT/"selecoes.csv")
        self.assertFalse(a.duplicated(["familia","metodo","i","parte"]).any())
        for nome in ("mapas","espacial"):
            g = a[(a.familia=="int5") & (a.metodo==nome)]
            self.assertEqual(len(g),250)
            for linha in g.itertuples():
                rng = np.random.default_rng(200000+linha.i)
                self.assertEqual(linha.grupo,"EBV*PSFSIZE_"+rng.choice(list("GRZ")))
        g = a[(a.familia=="fora") & (a.metodo=="espacial")]
        self.assertEqual(len(g),250)
        self.assertTrue(g.grupo.eq("RA_23").all())

    def test_cf5(self):
        a = pd.read_csv(OUT/"detector_ceus.csv")
        b = pd.read_csv(RAIZ/"saidas/c7/cf5_corrigidos.csv")
        # A reserva desta rodada é limpa. A de C7 continha novas injeções.
        v = a[(a.metodo=="cf5")&(a.familia!="reserva")].merge(b,on=["familia","i"])
        self.assertEqual(len(v),400)
        np.testing.assert_allclose(v.A,v.antes,atol=1.e-11)
        ref = b[b.familia=="limpo"].referencia.std()
        np.testing.assert_allclose(v.delta_I,(v.depois-v.limpo)/ref,atol=1.e-10)
        for nome in ("mapas","espacial"):
            g = a[a.metodo==nome]
            g = g[~g.disparo].merge(a[a.metodo=="cf5"],on=["familia","i"])
            np.testing.assert_allclose(g.A_x,g.A_y,atol=1.e-11)


if __name__=="__main__":
    unittest.main(verbosity=2)
