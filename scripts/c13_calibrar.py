"""Calibrar estatísticas a partir de saídas completas em campos independentes."""
from c13_selecao import OUT, C7, MODOS, HIST, NT, INICIO, N
import numpy as np
import pandas as pd
from src.simtreino import resposta as I, contexto as C, entrada as E
from src import vazamento as V

FAM = ("nulo","prior","pares","baixo")
TIPOS = ("sem_I","antigo","so_nulos","nulos_ativos","integral","sem_baixo")
COL = ["A"]+[f"{k}_{l}" for k in ("auto","cross") for l in V.BORDAS[:-1]]


def carregar(ate=N):
    cfg = C.carregar(OUT/"config.npz")
    dados = {}
    for fam in (*HIST,*FAM,"replica"):
        lotes = []
        indices = [0] if fam in HIST else range(INICIO+(NT if fam=="replica" else 0),INICIO+ate,32)
        for k in indices:
            a = C.carregar(OUT/"medidas"/f"{k}_{fam}.npz")
            assert str(a.pop("chave"))==str(cfg["chave"])
            a["id"] = k+np.arange(len(a["x"]))
            lotes.append(a)
        if lotes:
            dados[fam] = {k:np.concatenate([d[k] for d in lotes]) for k in lotes[0]}
    return dados


def empilhar(dados,fams):
    return {k:np.concatenate([dados[f][k] for f in fams]) for k in dados[fams[0]]}


def parte(a,idx):
    return {k:v[idx] for k,v in a.items()}


def ativacoes(a,m):
    expandiu = (a[m+"_esc"]>=0).any(1)
    ligado = (a["x"][:,:-1].sum(1)>0) & ~expandiu
    return np.column_stack([ligado,expandiu]).astype(float)


def ajustar(a,m,so_ativos=False):
    x = ativacoes(a,m) if so_ativos else a[m+"_x"]
    y,y0 = a[m+"_y"],a["y0"]
    coef = I.aprender(x,y,y0)
    # As versões são geradas em blocos de famílias com os mesmos ids.
    nf = len(a["id"])//len(np.unique(a["id"]))
    ids = a["id"].reshape(nf,-1)
    assert np.all(ids==ids[0])
    u = len(ids[0])
    delta = np.zeros((u,len(coef),len(COL)))
    for j in range(len(COL)):
        v = y0[:,j] if j else np.ones(len(x))
        gram = x.T@(v[:,None]*x)+10*v.mean()*np.eye(x.shape[1])
        # Derivada da equação dos momentos ao variar o peso de cada campo.
        erro = y[:,j]-y0[:,j]-v*(x@coef[:,j])
        z = x*erro[:,None]-10/len(x)*v[:,None]*coef[:,j]
        delta[:,:,j] = z.reshape(nf,u,-1).sum(0)@np.linalg.inv(gram)
    return coef,delta


def controle(a,m):
    y,y0 = a[m+"_y"],a["y0"]
    v = y0.copy()
    v[:,0] = 1.
    b = (y-y0).mean(0)/v.mean(0)
    inf = (y-y0-b*v)/v.sum(0)
    return b[None,:],inf[:,None,:]


def medir(a,m,tipo,modelo,sigma):
    y,y0 = a[m+"_y"],a["y0"]
    x = a[m+"_x"]
    if tipo=="sem_I":
        x = np.zeros((len(y),1))
    if tipo=="antigo":
        x = a["x"]
    if tipo=="so_nulos":
        x = np.ones((len(y),1))
    if tipo=="nulos_ativos":
        x = ativacoes(a,m)
    b,inf = modelo
    z = I.corrigir(y,x,b)
    den = y0.mean(0)
    den[0] = sigma
    v = (z-y0).mean(0)/den
    res = (z-y0-v*y0)/den
    res[:,0] = (z[:,0]-y0[:,0])/sigma
    # Jacobiano da razão de médias corrigida em relação aos coeficientes.
    h = (1+x@b)
    h[:,0] = 1.
    f = z/h
    f[:,0] = 1.
    jac = -(x.T@f)/len(x)/den
    cal = (jac*inf).sum(1)
    cov = np.cov(res.T)/len(x)+cal.T@cal
    ep = np.sqrt(np.diag(cov))
    for j in range(1,len(COL)):
        v[j] += 1
    return z,v,ep,cov,np.sqrt((cal**2).sum(0))


def executar():
    dados = carregar()
    sigma = dados["limpo"]["y0"][:,0].std(ddof=1)
    treino = {f:parte(dados[f],slice(0,NT)) for f in FAM}
    banco = empilhar(treino,FAM)
    grupos = np.random.default_rng(130113).permutation(NT)%5
    teste = {f:parte(dados[f],slice(NT,None)) if f in FAM else dados[f] for f in dados}
    assert set(banco["id"]).isdisjoint(np.concatenate([d["id"] for d in teste.values()]))
    linhas,ceus,bandas,cv = [],[],[],[]
    for m in MODOS:
        ajuste = ajustar(banco,m)
        nulo = controle(treino["nulo"],m)
        ativos = ajustar(treino["nulo"],m,True)
        abla = ajustar(empilhar(treino,FAM[:-1]),m)
        fixo = C.carregar(OUT/f"congelado_{m}.npz")
        assert str(fixo["chave"])==str(C.carregar(OUT/"config.npz")["chave"])
        for k,v in (("coef",ajuste),("nulo",nulo),("ativos",ativos)):
            np.testing.assert_allclose(v[0],fixo[k],atol=1.e-10)
        antigo = C.carregar(C7/"cf5_I.npz")["coef"]
        modelos = {"sem_I":(np.zeros((1,len(COL))),np.zeros((1,1,len(COL)))),
                   "antigo":(antigo,np.zeros((1,*antigo.shape))),
                   "so_nulos":nulo,"nulos_ativos":ativos,"integral":ajuste,"sem_baixo":abla}
        E.gravar(OUT/f"I_{m}.npz",coef=ajuste[0],nulo=nulo[0],ativos=ativos[0],grupo=grupos,
                 sem_baixo=abla[0],sigma=sigma)
        for j in range(5):
            mask = grupos[banco["id"]-INICIO]==j
            tr,va = parte(banco,~mask),parte(banco,mask)
            assert not set(tr["id"])&set(va["id"])
            b,_ = ajustar(tr,m)
            z = I.corrigir(va[m+"_y"],va[m+"_x"],b)
            tn = parte(treino["nulo"],grupos!=j)
            zn = I.corrigir(va[m+"_y"],np.ones((len(z),1)),controle(tn,m)[0])
            za = I.corrigir(va[m+"_y"],ativacoes(va,m),ajustar(tn,m,True)[0])
            for l,f in enumerate(FAM):
                ind = np.flatnonzero(mask) // NT == l
                for i,a,y0,nu,at in zip(va["id"][ind],z[ind],va["y0"][ind],zn[ind],za[ind]):
                    cv.append(dict(metodo=m,familia=f,i=i,parte=j,delta=(a[0]-y0[0])/sigma,
                                   auto_nulo=nu[1],cross_nulo=nu[7],auto_ativos=at[1],cross_ativos=at[7],
                                   auto=a[1],cross=a[7],ref_auto=y0[1],ref_cross=y0[7]))
        for fam,a in teste.items():
            esc = a[m+"_esc"]
            rms = a[m+"_rms"]
            n = len(esc)
            ativ = (esc>=0).any(1)
            harm = (esc>=136).any(1)
            for tipo in TIPOS:
                z,v,ep,cov,epcal = medir(a,m,tipo,modelos[tipo],sigma)
                key = dict(metodo=m,familia=fam,tipo=tipo)
                linha = dict(**key,n=n,disparos=ativ.sum(),harmonicos=harm.sum(),
                             frac_dobras=(esc>=0).mean(),rms=rms.mean(),ep_rms=rms.std(ddof=1)/np.sqrt(n),
                             vies=(z[:,0].mean()-1)/sigma,ep_vies=np.hypot(z[:,0].std(ddof=1)/np.sqrt(n)/sigma,epcal[0]))
                for k in (0,1,7,5,11):
                    nome = COL[k]
                    linha.update({nome:v[k],"ep_"+nome:ep[k],"cal_"+nome:epcal[k]})
                linha["cov_auto_cross"] = cov[1,7]
                linha["max95_2"] = np.max(abs(v[[1,7]]-1)+2.241403*ep[[1,7]])
                linhas.append(linha)
                for j,l in enumerate(V.BORDAS[:-1]):
                    for k,obs in ((j+1,"auto"),(j+7,"cross")):
                        bandas.append(dict(**key,ell=l,obs=obs,razao=v[k],ep=ep[k],ep_cal=epcal[k]))
                for i,idx in enumerate(a["id"]):
                    ceus.append(dict(**key,i=idx,disparo=ativ[i],harmonico=harm[i],rms=rms[i],
                                     amplitude=z[i,0],ref=a["y0"][i,0],
                                     auto=z[i,1],cross=z[i,7],ref_auto=a["y0"][i,1],ref_cross=a["y0"][i,7]))
    for nome,rows in (("resumo",linhas),("ceus",ceus),("bandas",bandas),("cruzado",cv)):
        pd.DataFrame(rows).to_csv(OUT/f"{nome}.csv",index=False)
    print("sigma",sigma)
    tab = pd.DataFrame(linhas)
    print(tab.query("tipo=='integral' or (familia in ['replica','int5','nulo'] and metodo=='mapas')")[
        ["metodo","familia","tipo","disparos","harmonicos","rms","vies","A","ep_A",
         "auto_2","ep_auto_2","cross_2","ep_cross_2","max95_2"]].round(5).to_string(index=False))


if __name__=="__main__":
    executar()
