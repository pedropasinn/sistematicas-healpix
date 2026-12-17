"""Testes de contrato e controles independentes para C9."""
import unittest
import json
import numpy as np
import pandas as pd
import healpy as hp
from src.fnl import OUT, NS, F, CAL, VAL, EDGES, METODOS, FAMILIAS, PAIRS
from src.fnl.ajuste import transferencia, modelo, perfil, resultados, GRID
from src.fnl.ceus import preparar, geometrias, campos, teoria
from src.fnl.bandas import Bandas
from src import metodos, espectro


class C9(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t=preparar()
        cls.geo=geometrias(cls.t)

    def test_nativos(self):
        self.assertFalse(set(CAL)&set(VAL))
        for f in F:
            meta=json.loads((OUT/f"nativo_{f}/meta.json").read_text())
            self.assertTrue(meta["completo"])
            self.assertEqual(meta["sementes"],list(VAL))
            self.assertEqual(meta["config"]["fnl"],f)
            self.assertEqual(len(list((OUT/f"nativo_{f}").glob("mock_*.npz"))),100)
            with np.load(OUT/f"nativo_{f}/mock_29000.npz") as g:
                d=next(campos(self.t,29000,teoria(f),False))
                np.testing.assert_allclose(d,g["delta"],rtol=1e-6,atol=1e-7)
                raw=np.load(OUT/"ceus_v2/29000.npy")[F.index(f)]
                for k,fam in enumerate(FAMILIAS[:6]):
                    np.testing.assert_array_equal(raw[k,:,0],self.geo[64]["soma"](g["n_"+fam]))

    def test_covariancia(self):
        for f in F:
            with np.load(OUT/f"teoria_{f}.npz") as g:
                np.testing.assert_allclose(g["L"]@g["L"].transpose(0,2,1),g["G"],atol=1e-13)
                self.assertGreaterEqual(np.linalg.eigvalsh(g["G"]).min(),-1e-14)
                self.assertGreater(g["G"][30,0,1],0.)
                with np.load(OUT/f"nativo_{f}/geometria.npz") as ref:
                    np.testing.assert_allclose(g["db"][:,0]*f,ref["delta_b"],rtol=2e-4)
                    np.testing.assert_allclose(g["c"][2:,0,0],ref["cl_pix"][2:],rtol=2e-4)

    def test_modos(self):
        for ns in NS:
            r=self.geo[ns]
            b=Bandas(r,self.t["taxa"])
            f=b.f
            # Densidade puramente linear em um dos mapas deve ser anulada.
            y=f[:,None]*b.mu*(1+.001*b.x[:,18,None])
            s=b.medir(y[None])
            for nome in ("p18","c18"):
                np.testing.assert_allclose(s[0,METODOS.index(nome)]+b.N[nome],0,atol=1e-15)
            self.assertTrue(all(np.intersect1d(hp.ring2nest(ns,b.h[b.d==j])//(ns//8)**2,
                hp.ring2nest(ns,b.h[b.d!=j])//(ns//8)**2).size==0 for j in range(5)))

    def test_pesos(self):
        r=self.geo[32]
        b=Bandas(r,self.t["taxa"])
        n=np.load(OUT/"ceus_v2/29000.npy")[0,0,:,0]
        n=np.bincount(r["pai"],n)
        for p in (16,18):
            F0=metodos.prever_fora_da_dobra("linear",n,b.f,r["s"][:,:p],b.d)
            w=b.pesos(n[:,None],p)[:,0]
            np.testing.assert_allclose(metodos.normalizar(1/w,b.f),F0,rtol=1e-9)
            y=espectro.sobredensidade(n,b.f,w)
            h=espectro.mapa_cheio(32,b.h,b.f*y)
            cl=hp.anafast(h,lmax=63,iter=0,pol=False)/b.sky-espectro.ruido_poisson(n,b.f,32,w)
            pot=np.array([np.average(cl[l:u],weights=2*np.arange(l,u)+1) for l,u in zip(EDGES,EDGES[1:])])
            got=np.load(OUT/"bandas_v2/29000.npy")[0,0,0,METODOS.index("peso"+str(p)),:,0]
            np.testing.assert_allclose(got,pot,rtol=1e-8,atol=1e-14)

    def test_lotes(self):
        for i in [*CAL,*VAL]:
            y=np.load(OUT/f"bandas_v2/{i}.npy")
            self.assertEqual(y.shape,(3,1 if i in CAL else 8,2,7,7,10))
            self.assertTrue(np.isfinite(y).all())

    def test_transferencia(self):
        c=np.stack([np.load(OUT/f"bandas_v2/{i}.npy") for i in CAL])[:,:,0]
        for ns in range(2):
            for metodo in ("peso16","peso18"):
                x=c[:,:,ns,0].mean(0)
                y=c[:,:,ns,METODOS.index(metodo)].mean(0)
                R,e=transferencia(x,y)
                np.testing.assert_allclose(x*R+e,y,atol=1e-18)
                np.testing.assert_allclose(e[:,:,PAIRS[:,0]==PAIRS[:,1]],0,atol=1e-18)

    def test_perfil(self):
        rng=np.random.default_rng(37)
        d=7
        mu=rng.normal(size=(3,d))
        c=rng.normal(size=(3,d,d))
        c=c@c.transpose(0,2,1)+np.eye(d)
        x=rng.normal(size=(3,d))
        chi,A,_=perfil(x,(mu,c,np.zeros(d),np.ones(d)))
        for i,f in enumerate(F):
            j=np.searchsorted(GRID,f)
            v=x-A[:,j,None]*mu[i]
            ref=np.sum(v*np.linalg.solve(c[i],v.T).T,axis=1)+np.linalg.slogdet(c[i])[1]
            np.testing.assert_allclose(ref,chi[:,j],atol=1e-10)
        chi=np.minimum((GRID-20)**2,(GRID+20)**2)
        res=resultados(chi[None],np.ones((1,len(GRID))),np.ones(len(GRID)))
        self.assertEqual(res["ilhas"][0],2)

    def test_cortes(self):
        plano=json.loads((OUT/"plano.json").read_text())
        r=pd.read_csv(OUT/"criterios.csv")
        a=pd.read_csv(OUT/"veredito.csv")
        self.assertEqual(len(r),576)
        self.assertEqual(len(a),24)
        self.assertTrue((r.n==100).all())
        v=r[r.familia.isin(plano["familias_obrigatorias"])].copy()
        v["aceita"]=(v.vies.abs()<.2*v.sigma)&v.cobertura.between(.55,.8)&(v.sigma<=1.2*v.ref)
        k=["ns","bins","metodo"]
        pd.testing.assert_series_equal(v.groupby(k).aceita.all().sort_index(),
             a.set_index(k).aprovado.sort_index(),check_names=False)


if __name__=="__main__":
    unittest.main(verbosity=2)
