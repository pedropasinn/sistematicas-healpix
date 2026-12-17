"""Verificações da rodada 3. Requer as saídas dos scripts de análise."""
import unittest

from c3_exposicoes import E, OUT
from src import populacao as P
import numpy as np
import pandas as pd


class Testes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = E.carregar()

    def test_visitas(self):
        tab = np.load(E.EXP/"ccds.npy", mmap_mode="r")
        with np.load(E.EXP/"csr.npz") as z:
            ptr, ids = z["ptr"], z["idx"]
        t = self.t
        inds = np.flatnonzero(t["mask"])
        for j in np.random.default_rng(4).choice(len(inds), 150, replace=False):
            i = inds[j]
            d = tab[ids[ptr[i]:ptr[i+1]]]
            for b in "grz":
                a = d[(d["banda"] == b.encode()) & (d["ccd_cuts"] == 0)]
                a = a[np.unique(a["expnum"], return_index=True)[1]]
                self.assertEqual(len(a), t["x"][j,t["nomes"].index("n_aceitas_"+b)])
                v = np.nanstd(a["airmass"].astype(float))
                self.assertAlmostEqual(v, t["x"][j,t["nomes"].index("sigma_ar_"+b)], places=7)

    def test_particoes(self):
        for modo in ("b8", "transferencia"):
            teste = np.zeros(len(self.t["f"]), int)
            for tr, va, te in E.particoes(self.t, modo):
                teste += te
                self.assertTrue(np.all(tr.astype(int)+va+te == 1))
                chave = self.t["pai" if modo == "b8" else "regiao"]
                self.assertEqual(len(np.intersect1d(chave[te], chave[tr|va])), 0)
            self.assertTrue(np.all(teste == 1))

    def test_estimador(self):
        t = self.t
        with np.load(OUT/"F_b8.npz") as z:
            w = 1/z["boost_46"]
        c = E.espectro.pseudo_cl(256, t["h"], E.espectro.sobredensidade(t["n"],t["f"],w),
                                 t["f"], lmax=300)-E.espectro.ruido_poisson(t["n"], t["f"], 256,w)
        tabela = pd.read_csv(OUT/"exposicoes/potencias.csv")
        np.testing.assert_allclose(E.bandas(c), tabela.query("destino=='sul' and modelo=='boost_46'").cl,
                                   atol=1e-14)
        esperado = E.espectro.chi2_densidade(t["n"], t["f"], t["x"][:, :16], w)[1]
        bins = E.grupos(t["x"][:,:16], t["f"])
        np.testing.assert_allclose([v for _,v in E.chi_mapas(t["n"], t["f"],w,bins)], esperado)

    def test_gam(self):
        rng = np.random.default_rng(379)
        t = dict(d=np.arange(1000)%5, f=rng.uniform(.3,1,1000), x=rng.normal(size=(1000,3)))
        n = np.column_stack([4.2*t["f"], rng.poisson(4*t["f"])])
        y = E.gam_lote(t,n,"b8",3)
        np.testing.assert_allclose(y[:,0], 1., atol=1e-10)
        np.testing.assert_allclose(y[:,1:], E.gam_lote(t,n[:,1:],"b8",3), atol=1e-6)

    def test_contagens(self):
        p = OUT/"populacao"
        q = pd.read_csv(p/"quintis.csv")
        t = self.t
        for _, grupo in q.query("regiao=='sul'").groupby("mapa"):
            self.assertEqual(grupo.n.sum(), t["n"].sum())
            self.assertAlmostEqual(grupo.area.sum(), t["area"], places=6)
        d = pd.read_csv(p/"densidade.csv")
        np.testing.assert_allclose(d.log_dens, d.log_brilho+d.log_mix, atol=1e-12)
        k = pd.read_csv(p/"ks_medias.csv")
        self.assertTrue((k.ks_grade <= k.ks+1e-12).all())
        self.assertTrue((k.p_holm_regiao >= k.p_bloco).all())

    def test_pesos(self):
        p = OUT/"populacao"
        cols = ["dz", "delta_cl", "mistura", "ep_delta_cl"]
        bruto = pd.read_csv(p/"impacto.csv").query(
            "regiao=='sul' and calibracao=='com_sigma' and ell==100").set_index("mapa")
        pes = pd.read_csv(p/"impacto_pesos.csv")
        np.testing.assert_allclose(pes.query("modelo=='bruto'").set_index("mapa").loc[bruto.index, cols],
                                   bruto[cols], atol=1e-12)
        self.assertTrue((pes.mistura >= -1e-12).all())

    def test_nz(self):
        p = OUT/"populacao"
        d = pd.read_csv(p/"nz.csv")
        np.testing.assert_allclose(d.groupby(["regiao","mapa","calibracao","q"]).massa.sum(), 1)
        alvo = np.genfromtxt(P.NZ,names=True)["bin_1_south"]
        g = d.query("regiao=='sul' and mapa=='EBV' and calibracao=='com_sigma'").pivot(
            index="q", columns="z", values="massa")
        q = pd.read_csv(p/"quintis.csv").query("regiao=='sul' and mapa=='EBV'")
        np.testing.assert_allclose(np.average(g, axis=0, weights=q.n), alvo/alvo.sum(), atol=1e-9)
        self.assertTrue((pd.read_csv(p/"impacto.csv").mistura >= -1e-12).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
