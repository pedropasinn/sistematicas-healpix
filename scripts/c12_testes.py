"""Auditoria da reprodução C9, das partições e dos resultados cruzados de C12."""
from itertools import combinations
import numpy as np
import pandas as pd
from src.fnl.rodada12 import OUT,C9,CAL,VAL,EXTRA,LIMIAR,RESERVA,bandas9
from src.fnl.ajuste import modelo,perfil
from src.fnl.cobertura12 import perfil12,calibrar


def ler(k):
    return pd.read_csv(OUT/(k+".csv"))


def testar():
    for a,b in combinations([CAL,VAL,EXTRA,LIMIAR,RESERVA],2):
        assert set(a).isdisjoint(b)
    assert calibrar(np.arange(1,225))==153
    cal=bandas9(CAL)
    teste=bandas9(VAL)[:,0]
    for k in [1,10]:
        u,A,_=perfil(teste[:,:,:k],modelo((None,cal),"p18",k))
        v,B=perfil12(cal,teste,None,k,movel=True)
        print("maior diferença em -2 ln L",k,np.max(abs(u-v)))
        np.testing.assert_allclose(u,v,atol=1e-10,rtol=0)
        np.testing.assert_allclose(A,B,atol=1e-12,rtol=0)
    c=ler("cobertura")
    np.testing.assert_allclose(c.query("metodo=='C9' and lote=='C9'").cobertura,[.47,.51])
    reg=ler("recortes")
    y=np.load(OUT/"potencias.npy")
    assert y.shape==(1+len(CAL)*2+len(RESERVA)+len(VAL),len(reg))
    idx=reg.query("regiao=='total' and mascara=='base' and p==18 and ajuste=='local' and l!=27").index
    np.testing.assert_allclose(y[1:257,idx],cal[:,0,:2,0],atol=1e-14,rtol=1.e-8)
    np.testing.assert_allclose(y[257:577,idx],np.load(OUT/"limpos32.npy")[-320:,:2,0],atol=1e-14)
    np.testing.assert_allclose(y[-100:,idx],bandas9(VAL)[:,1,:2,0],atol=1e-14)
    for mask in ["base","restrita"]:
        r=reg.query("mascara==@mask and p==18 and ajuste=='local' and l==2").set_index("regiao").area
        np.testing.assert_allclose(r.total,[r.norte+r.decals+r.des,r.gal_norte+r.gal_sul])
    a=ler("alinhamentos")
    assert (a.p_max>=a.p_ind-1e-10).all() and (a.p_cos_max>=a.p_cos-1e-10).all()
    assert a["cos"].abs().max()<=1+1e-10
    for grupo,ids in [("original",VAL),("cal",CAL),("val",VAL)]:
        j=int(grupo=="original")*2
        with np.load(OUT/f"espectros_{grupo}.npz") as arq:
            for nome,m in [("p18",2),("p18_comum",4)]:
                z=np.stack([np.load(C9/f"bandas_v2/{i}.npy")[:,j,0,m] for i in ids])
                np.testing.assert_allclose(arq[nome],z,atol=1e-14,rtol=1e-8)
    nl=ler("naolinear")
    assert (nl.calibrada.isna()==(nl.fnl!=0)).all()
    assert set(nl.modelo)==set(ler("custos").modelo)
    assert "mista" in set(nl.modelo)
    r=nl.query("bin==0 and fnl==0 and modelo=='p18'")
    np.testing.assert_allclose(r.query("cov=='movel' and familia=='original'")[["media","delta"]],[[17.17,19.31]])
    for b,k in [(1,1),(4,0)]:
        cols=["media","sigma","corte","cobertura","calibrada"]
        np.testing.assert_allclose(nl.query("bin==@k and modelo=='p18' and cov=='fixa' and familia=='limpo'")[cols],
                                   c.query("bins==@b and lote=='reserva' and metodo=='fixa512'")[cols],atol=1e-10)
    print("Partições, perfis, operadores, áreas, projeções e injeções conferidos.")


if __name__=="__main__":
    testar()
