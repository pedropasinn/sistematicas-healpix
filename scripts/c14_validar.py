"""Validação congelada. Os quantis nunca usam as sementes de teste."""
import json
import numpy as np
import pandas as pd
from src.fnl.neyman14 import OUT,P,GRID,F,NOS,NC,NT,N,ler,perfil,criticos,inverter


def main():
    y=ler("y")
    linhas=[]
    lim=[]
    individuais=[]
    custos=[]
    rng=np.random.default_rng(1407)
    bs=rng.integers(NT,size=(4000,NT))
    for m,nome in enumerate(P["mapas"]):
        ct,_=perfil(y[:,:NC,0,m],m)
        q=criticos(ct)
        c,A=perfil(y[:,NC:,:,m],m)
        ok,t,n=inverter(c,q)
        j=c.argmin(axis=-1)
        fhat=GRID[j]
        ahat=np.take_along_axis(A,j[...,None],axis=-1)[...,0]
        if nome=="bruto":
            bruto=fhat[:,:,0].std(1,ddof=1)
        if nome=="p18":
            padrao=fhat[:,:,0]
        custos.append(fhat[:,:,0])
        for k,f in enumerate(F):
            seeds=P["inicio"]+k*P["passo_seed"]+np.arange(NC,N)
            lim.append(dict(metodo=nome,fnl=f,q=q[k],posto=int(np.ceil(.68*(NC+1))),
                       n=NC,media_score=np.mean(ct[k,:,NOS[k]]-ct[k].min(1))))
            for l,fam in enumerate(P["familias"]):
                a=fhat[k,:,l]
                d=a-fhat[k,:,0]
                r=c[k,:,l,NOS[k]]-np.min(c[k,:,l],axis=-1)
                v=ok[k,:,l,k]
                np.testing.assert_array_equal(v,r<=q[k])
                b=a.mean()-f
                s=a.std(ddof=1)
                z=b/s if s>0 else np.inf
                cv=v.mean()
                tags=dict(metodo=nome,fnl=f,familia=fam)
                borda=(a==GRID.min())|(a==GRID.max())
                linhas.append(dict(**tags,n=NT,media=a.mean(),vies=b,sigma=s,z=z,ep=s/np.sqrt(NT),
                    delta=d.mean(),ep_delta=d.std(ddof=1)/np.sqrt(NT),A=ahat[k,:,l].mean(),
                    nominal=(r<=1).mean(),zero=(r<=q[2]).mean(),cobertura=cv,aceitos=v.sum(),
                    razao=s/bruto[k],bordas=borda.sum(),sem_no=(~ok[k,:,l].any(-1)).sum(),
                    vazios=(n[k,:,l]==0).sum(),ilhas=(n[k,:,l]>1).sum(),
                    vies_ok=abs(z)<.2,cob_ok=.55<=cv<=.80,dp_ok=s<=1.2*bruto[k]))
                individuais.append(pd.DataFrame(dict(seed=seeds,estimativa=a,A=ahat[k,:,l],lr=r,delta=d,
                        intervalos=n[k,:,l],**{f"aceita_{f0}":ok[k,:,l,h] for h,f0 in enumerate(F)})).assign(**tags))
        np.savez_compressed(OUT/f"perfis_{nome}.npz",corte=ct,teste=c,q=q)
    custo=[]
    for nome,u in zip(P["mapas"],custos):
        for k,f in enumerate(F):
            r=u[k,bs].std(1)/padrao[k,bs].std(1)-1
            custo.append(dict(metodo=nome,fnl=f,sigma=u[k].std(ddof=1),custo=u[k].std()/padrao[k].std()-1,
                        q025=np.quantile(r,.025),q975=np.quantile(r,.975)))
    tab=pd.DataFrame(linhas)
    tab["passa"]=tab.vies_ok&tab.cob_ok&tab.dp_ok
    tab.to_csv(OUT/"validacao.csv",index=False)
    pd.DataFrame(lim).to_csv(OUT/"limites.csv",index=False)
    pd.DataFrame(custo).to_csv(OUT/"custos.csv",index=False)
    pd.concat(individuais).to_csv(OUT/"individuais.csv.gz",index=False)
    resumo=tab.groupby("metodo")[["vies_ok","cob_ok","dp_ok","passa"]].sum()
    resumo.to_csv(OUT/"criterios.csv")
    print(resumo)
    veredito=dict(primaria="mista",n_celulas=30,aprovadas=resumo.index[resumo.passa==30].tolist(),
                  permite_inferencia=bool(resumo.loc["mista","passa"]==30))
    (OUT/"veredito.json").write_text(json.dumps(veredito,indent=2))


if __name__=="__main__":
    main()
