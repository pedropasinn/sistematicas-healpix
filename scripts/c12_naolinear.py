"""Resposta à seleção e custo empírico da projeção, com médias e covariâncias próprias."""
import numpy as np
import pandas as pd
from src.fnl import F
from src.fnl.rodada12 import OUT,VAL,LIMIAR,EXTRA,RESERVA
from src.fnl.cobertura12 import perfil12,estimar,calibrar,resumo


def carregar(nome):
    with np.load(OUT/f"espectros_{nome}.npz") as z:
        return dict(z)


def executar():
    cal,novos,val,original,distinta,interacao=map(carregar,
        ("cal","novos","val","original","distinta","interacao"))
    with np.load(OUT/"ruidos.npz") as z:
        shot=dict(z)
    soma=[]
    individuais=[]
    custo=[]
    n0=len(EXTRA)
    n1=n0+len(LIMIAR)
    for b in [None,0,1,2,3]:
        for m in cal:
            if b is not None and m.endswith("_comum"):
                continue
            novo=novos[m][:,0]
            grupos=[("limiar",0,novo[n0:n1],LIMIAR),("limpo",0,novo[n1:],RESERVA),
                    ("distinta",0,distinta[m][:,0],RESERVA),
                    ("interacao",0,interacao[m][:,0],RESERVA)]
            for j,f in enumerate(F):
                grupos.extend([("limpo_C9",f,val[m][:,j],VAL),("original",f,original[m][:,j],VAL)])
            test=np.concatenate([y for _,_,y,_ in grupos])
            for cov in (["fixa","movel"] if b is None and m=="p18" else ["fixa"]):
                chi,A=perfil12(cal[m],test,shot[m],10,extra=novo[:n0],bin_auto=b,
                               ncov=512 if cov=="fixa" else 256,movel=cov=="movel")
                i=0
                for fam,f,y,ids in grupos:
                    sl=slice(i,i+len(ids))
                    i=sl.stop
                    v=estimar(chi[sl],A[sl],f)
                    if fam=="limiar":
                        corte=calibrar(v["lr"])
                        continue
                    if fam in ("limpo","limpo_C9"):
                        ref=v["f"]
                    if fam=="limpo" and cov=="fixa":
                        if m=="p18":
                            padrao=ref
                        rng=np.random.default_rng(121224)
                        j=rng.integers(len(ids),size=(4000,len(ids)))
                        ratio=ref[j].std(1)/padrao[j].std(1)-1.
                        custo.append(dict(modelo=m,bin=0 if b is None else b+1,
                            sigma=ref.std(ddof=1),delta=ref.std(ddof=1)-padrao.std(ddof=1),
                            custo=ref.std()/padrao.std()-1.,q025=np.quantile(ratio,.025),
                            q975=np.quantile(ratio,.975)))
                    d=v["f"]-ref
                    info=dict(modelo=m,bin=0 if b is None else b+1,cov=cov,familia=fam,fnl=f)
                    r=resumo(v,corte,f)
                    if f!=0:
                        r.update(calibrada=np.nan,corte=np.nan)
                    soma.append(dict(**info,**r,delta=d.mean(),ep_delta=d.std(ddof=1)/np.sqrt(len(d)),
                                     delta_sigma=d.mean()/ref.std(ddof=1)))
                    individuais.append(pd.DataFrame(v).assign(**info,seed=list(ids),delta=d))
                assert i==len(test)
        print("bin",b,flush=True)
    pd.DataFrame(soma).to_csv(OUT/"naolinear.csv",index=False)
    pd.DataFrame(custo).to_csv(OUT/"custos.csv",index=False)
    pd.concat(individuais,ignore_index=True).to_csv(OUT/"ajustes.csv.gz",index=False)


if __name__=="__main__":
    executar()
