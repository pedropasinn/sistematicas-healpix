"""Testes numéricos das cinco tarefas. Requer a execução dos cálculos."""
import unittest
import json
import numpy as np
import pandas as pd
from src.seeing import OUT, ROOT, ler, V
from src.seeing.espectro import espectros, marginalizar
from src.seeing.amplitude import geometria


def tabela(nome):
    return pd.read_csv(OUT/(nome+".csv"))


class Testes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t=ler()

    def test_reserva(self):
        g=json.loads((OUT/"plano.json").read_text())
        a,b=set(g["desenvolvimento"]),set(g["teste"])
        self.assertFalse(a&b)
        self.assertEqual(a|b,set(self.t["pai"][self.t["m"]]))
        r=tabela("ranking")
        self.assertEqual(len(set(zip(r.a,r.b))),435)
        d=tabela("reserva")
        self.assertEqual(set(d.pai),b)
        np.testing.assert_allclose(d.selecionado,d.p10)

    def test_geometrias(self):
        for area in ["todos","sul"]:
            u,r,mu=geometria(self.t,area)
            self.assertEqual(u["n"].sum(),r["n"].sum())
            self.assertAlmostEqual(u["fpix"].sum(),64*r["fpix"].sum(),places=6)
            with np.load(OUT/f"cache/{area}.npz") as g:
                np.testing.assert_array_equal(r["hpix"],g["h"])
                self.assertEqual(np.linalg.matrix_rank(g["z"]),19)

    def test_lote(self):
        a=tabela("projecao")
        self.assertEqual(len(a),2106)
        self.assertTrue(((a.inferior<a.A)&(a.A<a.superior)).all())
        for _,d in a.query("familia!='dados'").groupby(["area","metodo","familia"]):
            self.assertEqual(sorted(d.i),list(range(50)))
        for nome in ["lognormal","gauss"]:
            ant=pd.read_csv(ROOT/f"saidas/c2/conjunta/{nome}.csv").query("metodo=='projecao'")
            d=a.query("area=='todos' and metodo==16").merge(ant,on=["familia","i"])
            self.assertEqual(len(d),len(ant))
            np.testing.assert_allclose(d.A_x,d.A_y,atol=1e-8,rtol=0)

    def test_injecao(self):
        d=tabela("curvas_injecao").query("i==-1")
        for k in ["rho","fraca"]:
            m=d.pivot(index=["banda","q"],columns="modelo",values=k)
            for j in ["suave","celulas"]:
                np.testing.assert_allclose(m[j],m.dados,atol=1e-7)
        z=tabela("injecao")
        self.assertEqual(len(z),1200)
        a=tabela("projecao").query("familia=='limpo'").sort_values(["area","metodo","i"])
        b=z.query("familia=='limpo' and metodo!='gam18'").sort_values(["area","metodo","i"])
        np.testing.assert_allclose(a.A,b.A,atol=1e-9,rtol=0)

    def test_transferencia(self):
        r=tabela("regioes")
        self.assertEqual(len(r),93)
        ant=pd.read_csv(ROOT/"saidas/c3/exposicoes/resumo.csv")
        for _,d in r.query("prior=='sem_prior' and p!=18").iterrows():
            k=ant[(ant.destino==d.destino)&(ant.modelo=="linear_"+str(d.p))].iloc[0]
            np.testing.assert_allclose([d.ganho,d.extras],[k.ganho,k.extras],rtol=1e-7)

    def test_mascaras(self):
        with np.load(OUT/"mascaras.npz") as m:
            M=m["M"]
            self.assertEqual(M.shape,(15,201,768))
            self.assertTrue((M.sum(0)>-1e-9).all())
            v=np.zeros((1,5,74))
            v[:,:,23]=1.
            b=espectros(v,np.full(5,.2),m["kernel"],m["pares"])
            np.testing.assert_allclose(b,0,atol=1e-12)

    def test_propagacao(self):
        with np.load(OUT/"resposta.npz") as m:
            np.testing.assert_allclose(m["teste"],m["F"],rtol=1e-8)
            self.assertTrue((np.linalg.eigvalsh(m["F"])>0).all())
        for k in ("principal_fracao","principal_completo","foto_fracao","foto_completo","espectros"):
            with np.load(OUT/f"termo_{k}.npz") as m:
                t,c=m["delta"],m["cov"]
                np.testing.assert_allclose(c,np.cov(m["replicas"],rowvar=False,ddof=0)*352,atol=1e-30)
                a,b=marginalizar(m["base"],np.diag(m["base"]**2),t,c,sigma=1.)
                np.testing.assert_allclose(a-m["base"],t,atol=1e-18)
                np.linalg.cholesky(b)


if __name__=="__main__":
    unittest.main(verbosity=2)
