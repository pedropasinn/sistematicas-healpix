"""Mapas, recortes e testes de alinhamento no bin 1. As estatísticas usam o mesmo operador nos mocks."""
import json
import numpy as np
import pandas as pd
import healpy as hp
from src.fnl.ceus import preparar,geometrias
from src.fnl.rodada12 import C9,OUT,CAL,VAL,RESERVA,EXTRA,contagens
from src.fnl.territorios12 import harmonicos,segmentar,adicionais,operador


def dados(t,r):
    real=r["soma"](t["n"])
    def mais(ids):
        return np.stack([np.load(C9/f"ceus_v2/{i}.npy",mmap_mode="r")[1,0,:,0] for i in ids])
    # Centro e escala tirados da calibração. As últimas duas amostras definem os postos.
    grupos=[contagens(CAL,0),contagens(RESERVA,0),mais(CAL),mais(VAL)]
    x=np.vstack([real[None],*grupos]).astype(float)/((256/64)**2*t["taxa"][0])-r["fpix"]
    s=np.cumsum([1]+list(map(len,grupos)))
    return x,[(0,slice(s[0],s[1]),slice(s[1],s[2])),(25,slice(s[2],s[3]),slice(s[3],s[4]))]


def analisar():
    t=preparar()
    g=geometrias(t)
    r=g[64]
    Y=harmonicos(g[32]["hpix"])
    regioes,ok,cortes=segmentar(t,g)
    nomes,x=adicionais(t,g)
    n,refs=dados(t,r)
    (OUT/"mapas.json").write_text(json.dumps(dict(nomes=nomes,limites=cortes.tolist()),indent=2))
    f=r["fpix"]
    mu=t["taxa"][0]*16
    registros=[]
    potencias=[]
    esc=[]
    angulos=[]
    contrastes=[]
    grupos=[]
    resultados=[]
    for nome,mask in regioes.items():
        for corte,keep in [("base",np.ones(len(f),bool)),("restrita",ok.all(1)),
                           ("EBV",ok[:,0]),("estrelas",ok[:,1])]:
            if nome!="total" and corte in ("EBV","estrelas"):
                continue
            m=mask&keep
            variantes=[("local",18),("local",16),("local",46)]
            if nome!="total":
                variantes.append(("global",18))
            if nome=="total":
                variantes.extend([("local",47),("local",49),("regional",18)])
            for escopo,p in variantes:
                M,tmp,sky,posto=operador(g,m,Y,x,"local" if escopo=="regional" else escopo,p)
                if escopo=="regional":
                    # Mesma janela total, projeções e monopolos por campanha.
                    M.fill(0.)
                    posto=0
                    for zona in ("norte","decals","des"):
                        Q,_,_,k=operador(g,m&regioes[zona],Y,x,"local",18)
                        M+=Q
                        posto+=k+1
                    posto-=1
                a=n@M
                info=dict(regiao=nome,mascara=corte,ajuste=escopo,p=p,posto=posto,
                          area=f[m].sum()*hp.nside2pixarea(64,degrees=True))
                for l,S in [(2,slice(0,21)),(5,slice(21,60)),(27,slice(0,60))]:
                    u=a[:,S]
                    norm=sky*u.shape[1]
                    shot=np.sum(f[:,None]*M[:,S]**2)/mu/norm
                    y=np.sum(u*u,axis=1)/norm-shot
                    if nome=="total" and corte=="base" and p==18 and escopo=="local" and l!=27:
                        arq=np.load(C9/"bandas_v2/dados.npy")
                        np.testing.assert_allclose(y[0],arq[0,2,int(l==5),0],rtol=1e-9)
                    potencias.append(y)
                    registros.append(dict(**info,l=l,ruido=shot))
                    # Alinhamento harmônico. Mantém os sinais dos mapas.
                    if escopo!="local" or p!=18 or l==27:
                        continue
                    cruz=u@tmp[:,S].T/norm
                    den=np.linalg.norm(tmp[:,S],axis=1)
                    for fnl,tr,te in refs:
                        sd=cruz[tr].std(0,ddof=1)
                        ids=np.flatnonzero((sd>1e-17)&(den>1e-12))
                        z=(cruz[:,ids]-cruz[tr][:,ids].mean(0))/sd[ids]
                        cos=cruz[:,ids]*norm/(den[ids]*np.linalg.norm(u,axis=1)[:,None])
                        angulos.append((fnl,abs(cos[te]).max(1)))
                        for j,k in enumerate(ids):
                            esc.append(dict(**info,l=l,fnl=fnl,grupo="base" if k<18 else "fora",
                                      mapa=nomes[k],z=z[0,j],cruz=cruz[0,k],
                                      cos=cos[0,j],
                                      p_cos=(1+(abs(cos[te,j])>=abs(cos[0,j])).sum())/(1+len(cos[te])),
                                      p_ind=(1+(abs(z[te,j])>=abs(z[0,j])).sum())/(1+len(z[te]))))
                            grupos.append((fnl,np.abs(z[te,j]).copy()))
        print(nome,flush=True)
    # Correção pela busca simultânea em todas as regiões, bandas, mapas e duas máscaras.
    for fnl,tr,te in refs:
        maximo=np.max([v for tag,v in grupos if tag==fnl],axis=0)
        maxcos=np.max([v for tag,v in angulos if tag==fnl],axis=0)
        for row in esc:
            if row["fnl"]==fnl:
                row["p_cos_max"]=(1+(maxcos>=abs(row["cos"])).sum())/(1+len(maxcos))
                row["p_max"]=(1+(maximo>=abs(row["z"])).sum())/(1+len(maximo))
    pd.DataFrame(esc).to_csv(OUT/"alinhamentos.csv",index=False)
    tab=pd.DataFrame(registros)
    P=np.column_stack(potencias)
    np.save(OUT/"potencias.npy",P)
    tab.to_csv(OUT/"recortes.csv",index=False)
    for fnl,tr,te in refs:
        sd=P[tr].std(0,ddof=1)
        media=P[tr].mean(0)
        z=(P-media)/sd
        busca=tab.query("ajuste=='local' and p==18 and l!=27 and mascara in ['base','restrita']").index
        maximo=z[te][:,busca].max(1)
        for j,row in tab.iterrows():
            resultados.append(dict(**row,fnl=fnl,real=P[0,j],media=media[j],dp=sd[j],z=z[0,j],
                p_cauda=(1+(P[te,j]>=P[0,j]).sum())/(1+len(P[te])),
                p_max=(1+(maximo>=z[0,j]).sum())/(1+len(maximo)) if j in busca else np.nan))
            if row.ajuste=="global":
                continue
            a=row.regiao
            b=row.l
            idx=tab.query("regiao==@a and l==@b and ajuste=='local' and mascara=='base' and p==18").index[0]
            if idx==j:
                continue
            dif=P[:,idx]-P[:,j]
            contrastes.append(dict(**row,fnl=fnl,queda=dif[0],esperada=dif[tr].mean(),
                z=(dif[0]-dif[tr].mean())/dif[tr].std(ddof=1),
                p_queda=(1+(dif[te]>=dif[0]).sum())/(1+len(dif[te]))))
    pd.DataFrame(resultados).to_csv(OUT/"excesso.csv",index=False)
    pd.DataFrame(contrastes).to_csv(OUT/"quedas.csv",index=False)


if __name__=="__main__":
    analisar()
