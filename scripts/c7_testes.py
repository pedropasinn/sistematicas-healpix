"""Verificações independentes de dobras, calibração e regeneração do Colab."""
from c7_ambiente import OUT
import numpy as np
import pandas as pd
import unittest
from src.simtreino import contexto as C, resposta as I
from src import vazamento as V


class Testes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t, cls.r, cls.q, cls.w, cls.s = C.dados_base(OUT)

    def test_sem_pixel_proprio(self):
        for k in (2,5):
            d = C.divisao(self.r,k)
            pai = V.pais(self.r["hpix"],64,8)
            self.assertEqual(len(np.unique(pai)), len(np.unique(pai*k+d)))
            # Uma mudança no próprio bloco não pode mudar sua previsão antes
            # da constante de normalização global. Use razões dentro da parte.
            n = C.carregar(OUT/"validacao/linear.npz")["n"][0].astype(float)
            aj = C.cruzado(self.r,self.q,C.nulos(self.t,self.r)[:128],self.s,k,nt=96)
            j = d == 0
            x = np.stack([n,n*(1+j)])
            p,_ = C.aplicar(x,self.q,self.w,aj)
            np.testing.assert_allclose(p[1,j]/p[0,j],p[1,j][0]/p[0,j][0],atol=1.e-10)
            self.assertTrue((aj[0][1][j]==0).all())

    def test_identidade(self):
        rng = np.random.default_rng(71)
        x = rng.normal(size=(400,8))
        y = rng.uniform(.5,2,(400,13))
        b = I.aprender(x,y,y)
        np.testing.assert_array_equal(I.corrigir(y,x,b),y)
        np.testing.assert_array_equal(I.corrigir(y,x*0,b+1),y)

    def test_p10(self):
        q = C.carregar(OUT/"P10.npz")["q"]
        self.assertEqual(q.shape[1],self.q.shape[1]+2)
        a = C.p10(self.t,self.r,self.w)
        np.testing.assert_allclose(q@(q.T@(self.w[:,None]*a)), a, atol=1.e-8)

    def test_interacoes(self):
        ref = pd.read_csv(C.H5/"interacoes.csv").query("metodo=='largo'")
        g = pd.read_csv(OUT/"H_corrigidos.csv")
        for i in (1,3,5):
            x = g[g.familia=="int"+str(i)]
            v = ref[np.isclose(ref.amp,i/100)]
            np.testing.assert_allclose(x.antes,v.A,rtol=1.e-10)

    def test_colab(self):
        pasta = OUT/"teste/ns64"
        if not (pasta/"validacao_02.npz").exists():
            self.skipTest("Rodar o ensaio reduzido de c7_a100 antes deste teste")
        for fam in V.FAMILIAS[1:]:
            n = C.carregar(OUT/f"validacao/{fam}.npz")["n"]
            for i in range(3):
                with np.load(pasta/f"validacao_{i:02d}.npz") as z:
                    np.testing.assert_array_equal(n[i],z[fam+"_n"])


if __name__=="__main__":
    unittest.main(verbosity=2)
