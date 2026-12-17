"""Injeta no Sul nativo. O estimador de A usa o mesmo monopolo e N de C2."""
import numpy as np
import pandas as pd
from src import exposicao_feats as E
from src.seeing import ler, OUT, V, sul
from src.seeing.injecao import amostra, superficies, injetar
from src.seeing.amplitude import geometria, inferir


def main():
    t = ler()
    fracas = amostra(t)[-1]
    m = t["m"]
    u = sul(t)
    f,n = u["fpix"],u["n"]
    qs, taxas = superficies(t,fracas)
    media = t["n"].sum()/t["fpix"].sum()
    p = fracas.sum()/n.sum()
    np.savez_compressed(OUT/"injecao_mapas.npz",hpix=u["hpix"],q=qs,p=p,**taxas)
    curvas = []
    def curva(nome,i,y,h):
        for banda,q in zip("rz",qs):
            cont = np.bincount(q,y)
            rho = cont/np.bincount(q,f)/(y.sum()/f.sum())
            frac = np.bincount(q,h)/cont
            for j in range(5):
                curvas.append(dict(modelo=nome,i=i,banda=banda,q=j+1,rho=rho[j],fraca=frac[j]))
    curva("dados",-1,n,fracas)
    for nome,par in taxas.items():
        curva(nome,-1,par.sum(0)*f,par[0]*f)
    geos = {a:geometria(t,a) for a in ("sul","todos")}
    # Acumular contagens no Norte separadamente para combinar com o Sul ponderado.
    norte = []
    cont = {nome:np.empty((len(n),50),dtype=np.int32,order="F") for nome in ["limpo",*taxas]}
    for i in range(50):
        with np.load(V.MOCKS/f"mock_{i:04d}.npz") as arq:
            y,d = arq["n_limpo"], arq["delta"][m].astype(float)
        cont["limpo"][:,i]=y[m]
        norte.append(geos["todos"][1]["soma"](y*(~m)))
        for nome,(a,h) in injetar(y[m],d,f,media,p,taxas,i).items():
            cont[nome][:,i]=a
            curva(nome,i,a,h)
    pd.DataFrame(curvas).to_csv(OUT/"curvas_injecao.csv",index=False)
    print("injeção pronta",flush=True)
    vet = dict(x=u["s"],f=f,d=t["d"])
    resultados = []
    for nome,y in cont.items():
        pred = E.gam_lote(vet,y.astype(float),"b8",18)
        print("GAM",nome,flush=True)
        # Na área toda mantém o total do Sul. Restante do céu conservado pixel a pixel.
        peso = y/pred
        del pred
        peso *= y.sum(0)/peso.sum(0)
        for a,(_,r,mu) in geos.items():
            with np.load(OUT/f"cache/{a}.npz") as arq:
                d,w,z = arq["d"],arq["w"],arq["z"]
                np.testing.assert_array_equal(arq["h"],r["hpix"])
                np.testing.assert_array_equal(arq["mu"],mu)
            idx = r["inv"] if a=="sul" else r["inv"][m]
            for metodo,h in [("projecao",y),("gam18",peso)]:
                baixa = np.column_stack([np.bincount(idx,v,minlength=len(mu)) for v in h.T])
                if a=="todos":
                    baixa += np.array(norte).T
                df = inferir([(nome,i) for i in range(50)],baixa/mu[:,None]-1,d,w,z,
                             (0,16,18) if metodo=="projecao" else (0,))
                df["metodo"] = df.metodo.astype(str) if metodo=="projecao" else metodo
                resultados.append(df.assign(area=a))
            del w
        del peso
        pd.concat(resultados).to_csv(OUT/"injecao.csv",index=False)
    total = pd.concat(resultados)
    resumo = []
    for (a,k),g in total.groupby(["area","metodo"]):
        base = total.query("area==@a and metodo=='0' and familia=='limpo'").set_index("i").A
        giro = g.pivot(index="i",columns="familia",values="A")
        for fam,v in giro.items():
            delta = v-giro.limpo
            h = g[g.familia==fam]
            resumo.append(dict(area=a,metodo=k,familia=fam,vies=v.mean()-1,ep=v.sem(),
                pareado=delta.mean(),ep_par=delta.sem(),contra_bruto=(v-base).mean(),
                ep_bruto=(v-base).sem(),rmse=np.sqrt(((v-1)**2).mean()),
                largura=h.largura.mean(),cobre=h.cobre.mean()))
    pd.DataFrame(resumo).to_csv(OUT/"resumo_injecao.csv",index=False)


if __name__=="__main__":
    main()
