"""Verificações de isolamento, regressão, calibração e transporte."""
from c13_ambiente import OUT,RAIZ
import unittest
import numpy as np
import pandas as pd
from c13_calibrar import carregar, empilhar, ajustar, controle, medir, FAM, COL, HIST
from src.simtreino import resposta as I, contexto as C
from src.transferencia import selecao as S, detector as D


class Testes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = carregar(512)

    def test_c10(self):
        prev = pd.read_csv(RAIZ/"saidas/c10/detector_ceus.csv")
        for fam in HIST:
            a = self.d[fam]
            g = prev[(prev.familia==fam)&(prev.metodo=="mapas")].sort_values("i")
            self.assertEqual(len(g),50)
            np.testing.assert_array_equal((a["mapas_esc"]>=0).any(1),g.disparo)
            np.testing.assert_allclose(a["mapas_y"][:,0],g.A,rtol=2.e-6,atol=1.e-8)
            np.testing.assert_allclose(a["mapas_rms"],g.rms,atol=2.e-7)

    def test_integral(self):
        banco = empilhar(self.d,FAM)
        for modo in ("mapas","regional"):
            fit = ajustar(banco,modo)
            self.assertTrue(np.isfinite(fit[0]).all())
            np.testing.assert_allclose(fit[1].sum(0),0,atol=1.e-10)
            z,v,ep,cov,_ = medir(self.d["int5"],modo,"integral",fit,.019164)
            self.assertEqual(z.shape,(50,13))
            self.assertGreaterEqual(np.linalg.eigvalsh(cov).min(),-1.e-12)
            self.assertTrue(np.isfinite(ep).all())

    def test_nulos(self):
        a = self.d["nulo"]
        for m in ("mapas","regional"):
            b,inf = controle(a,m)
            z = I.corrigir(a[m+"_y"],np.ones((512,1)),b)
            np.testing.assert_allclose(z.mean(0),a["y0"].mean(0))
            np.testing.assert_allclose(inf.sum(0),0,atol=1.e-10)

    def test_invariancia(self):
        rng = np.random.default_rng(13109)
        e = rng.uniform(10.,15.,300)
        te = np.arange(300)%5==0
        w = e*~te
        w /= w.sum()
        a = rng.normal(size=(300,2))
        a -= w@a
        lam,u = np.linalg.eigh(a.T@(w[:,None]*a))
        d = np.column_stack([w,w[:,None]*(a@u)/lam])/e[:,None]
        z = rng.normal(size=(300,21))
        n = rng.poisson(e,size=(200,300))
        (tf,tr,grupos),v = S.ajustar(n,z,[0,2,6,9,14,21],d,e,150)
        n[:,te] *= 100
        vv,_ = S.medir(S.escores(n,tf,tr),grupos)
        np.testing.assert_array_equal(v,vv)
        self.assertTrue((tf[te]==0).all())

    def test_regional(self):
        cfg = C.carregar(OUT/"config.npz")
        self.assertEqual(len(cfg["nomes"]),145)
        self.assertEqual(len(set(cfg["nomes"])),145)
        self.assertFalse(any(k.startswith("RA_") for k in cfg["nomes"]))
        for a in self.d.values():
            for m in ("mapas","regional"):
                self.assertTrue((a[m+"_esc"]< (136 if m=="mapas" else 145)).all())
            iguais = (a["mapas_esc"]==a["regional_esc"]).all(1)
            np.testing.assert_allclose(a["mapas_y"][iguais],a["regional_y"][iguais])

    @unittest.skipUnless((OUT/"cruzado.csv").exists(),"Aguardando medições completas")
    def test_crossfit(self):
        cv = pd.read_csv(OUT/"cruzado.csv")
        self.assertEqual(len(cv),2*4*1536)
        self.assertTrue(cv.groupby("i").parte.nunique().eq(1).all())
        self.assertFalse(cv.duplicated(["metodo","familia","i"]).any())
        vals = pd.read_csv(OUT/"ceus.csv")
        self.assertFalse(vals.i.isin(cv.i).any())
        self.assertTrue((vals.query("familia=='replica'").i>=44536).all())
        self.assertEqual(vals.query("metodo=='mapas' and tipo=='integral' and familia=='replica'").i.nunique(),512)
        self.assertTrue(np.isfinite(pd.read_csv(OUT/"resumo.csv").select_dtypes("number")).all().all())


if __name__=="__main__":
    unittest.main(verbosity=2)
