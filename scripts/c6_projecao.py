from src.seeing import ler, OUT, ROOT, V
from src.seeing.amplitude import geometria, matrizes, inferir, resumo
import pandas as pd
import numpy as np


def main():
    import sys
    t = ler()
    geos = {a:geometria(t,a) for a in ("todos","sul")}
    retomar = "--gauss" in sys.argv
    dados = [pd.read_csv(OUT/"projecao.csv").query("familia!='gauss'")] if retomar else []
    for gauss in ((True,) if retomar else (False, True)):
        fams = V.FAMILIAS[:1] if gauss else V.FAMILIAS[1:]
        chaves = [] if gauss else [("dados",-1)]
        ys = {a:[] if gauss else [r["n"]] for a,(_,r,_) in geos.items()}
        for i in range(50):
            for fam,_,n,_ in V.ceus(t,i,fams):
                chaves.append((fam,i))
                for a,(_,r,_) in geos.items():
                    ys[a].append(r["soma"](n if a=="todos" else n[t["m"]]))
        for a,(u,r,mu) in geos.items():
            d,w,z = matrizes(u,r,mu,gauss)
            if not gauss:
                np.savez(OUT/f"cache/{a}.npz",d=d,w=w,z=z,h=r["hpix"],mu=mu)
            y = np.column_stack(ys[a])/mu[:,None]-1
            df = inferir(chaves,y,d,w,z)
            del w
            if a=="todos":
                ant = pd.read_csv(ROOT/"saidas/c2/conjunta"/("gauss.csv" if gauss else "lognormal.csv"))
                ref = ant.query("metodo=='projecao'").set_index(["familia","i"]).sort_index()
                novo = df.query("metodo==16").set_index(["familia","i"]).sort_index()
                assert novo.index.equals(ref.index)
                np.testing.assert_allclose(novo.A,ref.A,atol=1e-8,rtol=0)
                print("dif C2",abs(novo.A-ref.A).max(),flush=True)
            dados.append(df.assign(area=a))
            total = pd.concat(dados)
            total.to_csv(OUT/"projecao.csv",index=False)
            resumo(total).to_csv(OUT/"resumo_projecao.csv",index=False)
            print(a,gauss,len(df),flush=True)


if __name__=="__main__":
    main()
