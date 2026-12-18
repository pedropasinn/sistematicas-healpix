"""Auditoria antes da abertura. Só simulações e mapas de imagem."""
import json
import hashlib
from zipfile import ZipFile
import numpy as np
import pandas as pd
from src.fnl import CAL,VAL,ROOT
from src.fnl.rodada12 import NOVOS
from src.fnl.rodada14 import OUT,PACK,P
from src.fnl.neyman14 import GRID,NC,NT,F,NOS,SUP,inverter,intervalos,ler,criticos,perfil


def testar_base():
    for line in (OUT/"congelado.sha256").read_text().splitlines():
        h,k=line.split()
        assert hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==h
    with ZipFile(OUT/"c14_colab.zip") as z:
        assert z.testzip() is None
        assert z.read("c14_lote.py")== (ROOT/"scripts/c14_lote.py").read_bytes()
        assert z.read("plano.json")== (ROOT/"src/fnl/plano14.json").read_bytes()
        assert z.read("insumos.npz")== (PACK/"insumos.npz").read_bytes()
    with np.load(OUT/"treino.npz") as a:
        c=a["cal"]
        assert c.shape==(256,3,7,7,10)
        assert a["extra"].shape==(256,7,7,10)
        for m in range(len(P["mapas"])):
            u,A=perfil(c[0,0,m],m)
            assert u.shape==A.shape==GRID.shape
            v=np.repeat(u[None,None,:],len(F)*NC,axis=0).reshape(len(F),NC,-1)
            q=criticos(v)
            aceitos,_,_=inverter(u,q)
            assert aceitos.all()
    # Duas ilhas e conjunto vazio, inclusive limites do suporte.
    x=np.minimum((GRID+10)**2,(GRID-25)**2)
    ok,t,n=inverter(x,np.ones(len(F)))
    np.testing.assert_array_equal(F[ok],[-10,25])
    assert n==2 and intervalos(t)==[(-11.,-9.),(24.,26.)]
    assert intervalos(np.ones(SUP.sum()))==[]
    assert intervalos(-np.ones(SUP.sum()))==[(-25.,50.)]
    print("Bases congeladas, pacote, treino e inversão conferidos.",flush=True)


def testar_lote():
    d=pd.read_csv(OUT/"individuais.csv.gz")
    v=pd.read_csv(OUT/"validacao.csv")
    L=pd.read_csv(OUT/"limites.csv")
    assert len(d)==210*NT and len(v)==210 and len(L)==42
    assert not d.duplicated(["seed","familia","metodo"]).any()
    ids=set(P["inicio"]+k*P["passo_seed"]+i for k in range(6) for i in range(NC+NT))
    assert len(ids)==1728 and ids.isdisjoint(set(CAL)|set(VAL)|set(NOVOS))
    assert all((OUT/f"lote/{s}.npz").is_file() for s in ids)
    assert len(d.seed.unique())==6*NT and set(d.seed).issubset(ids)
    assert ((d.seed-P["inicio"])%P["passo_seed"]>=NC).all()
    y=ler("y")
    for m,nome in enumerate(P["mapas"]):
        with np.load(OUT/f"perfis_{nome}.npz") as a:
            c=a["corte"]
            score=c[np.arange(6),:,NOS]-c.min(-1)
            q=np.sort(score,axis=1)[:,109]
            np.testing.assert_allclose(q,a["q"])
            for k,f in enumerate(F):
                u=a["teste"][k]
                lr=u[:,:,NOS[k]]-u.min(-1)
                r=v[(v.metodo==nome)&(v.fnl==f)].set_index("familia").loc[P["familias"]]
                np.testing.assert_allclose(r.cobertura,(lr<=q[k]).mean(0))
                np.testing.assert_allclose(r.vies,GRID[u.argmin(-1)].mean(0)-f)
            novo,_=perfil(y[0,NC,0,m],m)
            np.testing.assert_allclose(novo,a["teste"][0,0,0],atol=1.e-9)
    s=ler("see")
    np.testing.assert_allclose(s[...,1]-s[...,0],s[...,2:].sum(-1),atol=1e-15)
    t=pd.read_csv(OUT/"transferencia.csv")
    assert len(t)==252
    for i,f in enumerate(F):
        a=s[i,:NC,:,2,0]
        u=t[(t.fnl==f)&(t.regiao=="des")&(t.l==2)&(t.calibracao==t.cenario)]
        np.testing.assert_allclose(u["T"],a[:,:,1].mean(0)/a[:,0,0].mean())
    print("Sementes, 210 células, 42 limites, decomposição e transferência conferidos.",flush=True)
    (OUT/"auditoria.json").write_text(json.dumps(dict(sementes=len(ids),perfis=len(d),limites=len(L),
        celulas=len(v),congelado=True,veredito=json.loads((OUT/"veredito.json").read_text())),indent=2))


if __name__=="__main__":
    testar_base()
    testar_lote()
