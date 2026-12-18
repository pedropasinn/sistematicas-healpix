"""Ablações pareadas de verossimilhança em céus limpos."""
import numpy as np
import pandas as pd
from scipy.stats import skew
from src.fnl.ceus import preparar,geometrias
from src.fnl.bandas import Bandas
from src.fnl.rodada12 import OUT, BASE,CAL,VAL,EXTRA,LIMIAR,RESERVA,NOVOS,contagens,bandas9,comprimir,METODOS
from src.fnl.cobertura12 import perfil12,estimar,calibrar,resumo,separar,transformar


def medir(b):
    lotes=[]
    for i in range(0,len(NOVOS),20):
        n=comprimir(contagens(NOVOS[i:i+20]),b.r["pai"])
        lotes.append(b.medir(n)[:,METODOS.index(BASE)])
    return np.concatenate(lotes)


def main():
    t=preparar()
    b=Bandas(geometrias(t)[32],t["taxa"])
    shot=b.N[BASE]
    arquivo=OUT/"limpos32.npy"
    if not arquivo.exists():
        y=medir(b)
        np.save(arquivo,y)
    y=np.load(arquivo)
    cal=bandas9(CAL)
    antigos=bandas9(VAL)[:,0]
    extra=y[:len(EXTRA)]
    teste=np.concatenate([antigos,y[len(EXTRA):]])
    part={"C9":slice(0,len(VAL)),"limiar":slice(len(VAL),len(VAL)+len(LIMIAR)),
          "reserva":slice(-len(RESERVA),None)}
    configs={"C9":dict(movel=True),"raiz_movel":dict(movel=True,raiz=True),
             "movel64":dict(movel=True,ncov=64),"movel128":dict(movel=True,ncov=128),
             "fixa64":dict(ncov=64),"fixa128":dict(ncov=128),"fixa256":{},
             "fixa512":dict(ncov=512),"raiz_fixa":dict(raiz=True,ncov=256),
             "raiz512":dict(raiz=True,ncov=512),"sem_baixas":dict(inicio=8,movel=True),
             "fixa_sem_baixas":dict(inicio=8,ncov=512),"inteira":dict(ncov=512,shrink=1.)}
    linhas,ind=[],[]
    for nome in ("autos_movel","autos_fixa"):
        configs[nome]=dict(autos=True,movel=nome=="autos_movel",ncov=256 if nome=="autos_movel" else 512)
    for nb,k in [(1,1),(4,10)]:
        for nome,cfg in configs.items():
            if nb==1 and cfg.get("autos"):
                continue
            chi,A=perfil12(cal,teste,shot,k,extra=extra,**cfg)
            x=estimar(chi,A)
            corte=calibrar(x["lr"][part["limiar"]])
            for grupo,s in part.items():
                g=separar(x,s)
                linhas.append(dict(bins=nb,metodo=nome,lote=grupo,**resumo(g,corte)))
                ids={"C9":VAL,"limiar":LIMIAR,"reserva":RESERVA}[grupo]
                ind.append(pd.DataFrame(g).assign(bins=nb,metodo=nome,lote=grupo,seed=list(ids)))
            print(nb,nome,flush=True)
    pd.DataFrame(linhas).to_csv(OUT/"cobertura.csv",index=False)
    tab=pd.concat(ind,ignore_index=True)
    tab.to_csv(OUT/"perfis_limpos.csv",index=False)
    dif=[]
    for nb in (1,4):
        u=tab.query("bins==@nb and lote=='reserva'").pivot(index="seed",columns="metodo",values="lr")
        for a,z in [("C9","fixa256"),("C9","raiz_movel"),("fixa256","fixa512"),
                    ("fixa512","raiz512"),("C9","sem_baixas"),("fixa512","inteira")]:
            d=(u[z]<=1).astype(int)-(u[a]<=1).astype(int)
            dif.append(dict(bins=nb,origem=a,destino=z,delta=d.mean(),ep=d.sem()))
    pd.DataFrame(dif).to_csv(OUT/"contrastes.csv",index=False)
    assim=[]
    for raiz in (False,True):
        v=transformar(teste[part["reserva"]],cal[:,0].mean(0),shot,raiz)
        for j in [0,1,2]:
            for i,k in enumerate((0,4,7,9)):
                assim.append(dict(raiz=raiz,banda=j,bin=i+1,assimetria=skew(v[:,j,k],bias=False)))
    pd.DataFrame(assim).to_csv(OUT/"assimetria.csv",index=False)


if __name__=="__main__":
    main()
