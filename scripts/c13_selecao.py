"""Gerar medições pareadas com seleção dentro do laço e sem usar o teste no ajuste."""
from c13_ambiente import OUT, RAIZ
import numpy as np
from src.simtreino import contexto as C, entrada as E, modelo as M, resposta as I, medidas as B
from src.transferencia import selecao as S, detector as D
from src import vazamento as V

C7 = RAIZ/"saidas/c7"
INICIO, NT, N = 43000,1536,2048
MODOS = ("mapas","regional")
HIST = ("limpo","int5","fora","linear","nao_linear","nao_local","degrau","aditiva")


def preparar(t,r,q,w,s,z,borda):
    n = C.nulos(t,r)
    aj = C.cruzado(r,q,n,s,5)
    rng = np.random.default_rng(101042)
    cal = [rng.poisson(r["e"]*(1+d.astype(float))).astype(np.float32)
           for _,d in C.campos(t,r,C7,30000,1280)]
    n = np.vstack([n[:NT],*cal])
    del cal
    ajustes,qui = [],[]
    for j,(_,d,_) in enumerate(aj):
        m,v = S.ajustar(n,z,borda,d,r["e"],NT)
        ajustes.append(m)
        qui.append(v)
        print("Parte",j,flush=True)
    qui = np.stack(qui)
    cortes = [D.decisao(qui,NT,1280,k)[0] for k in (S.MAPAS,qui.shape[-1])]
    print("Cortes",cortes,flush=True)
    np.testing.assert_allclose(cortes[0],17.754599986049698,rtol=1.e-5)
    return aj,ajustes,cortes


def simulacoes(t,r,w,z,borda,base,g):
    x = M.padronizar(r["s"],w)
    ebv = r["nomes"].index("EBV")
    psf = [r["nomes"].index("PSFSIZE_"+k) for k in "GRZ"]
    pares = [(i,j) for i in range(16) for j in range(i) if not
             (ebv in (i,j) and (i in psf or j in psf))]
    for k,d in C.campos(t,r,OUT,INICIO,N):
        rng = np.random.default_rng(1300000+k)
        taxa = r["e"]*(1+d.astype(float))
        n0 = rng.poisson(taxa)
        yield k,"nulo",d,n0,n0,np.ones_like(taxa)
        for fam in ["prior","pares","baixo"]+(["replica"] if k>=INICIO+NT else []):
            if fam=="prior":
                f,extra = C.sortear(base,w,g,rng,(k+np.arange(len(d)))%7)
                f += extra
            else:
                f = []
                for _ in d:
                    if fam=="baixo":
                        l = rng.integers(S.MAPAS,len(borda)-1)
                        v = z[:,borda[l]:borda[l+1]]
                        u = v@rng.normal(size=v.shape[1])
                    else:
                        i,j = (ebv,rng.choice(psf)) if fam=="replica" else pares[rng.integers(len(pares))]
                        def curva(a):
                            v = np.tanh(rng.uniform(1,3)*(x[:,a]-rng.uniform(-.6,.6)))
                            return v-w@v
                        u = curva(i)*curva(j)
                    amp = .05 if fam=="replica" else rng.uniform(.01,.07)
                    u = M.padronizar(u,w)
                    f.append(1+min(amp,.75/(-u.min()))*u)
                f = np.stack(f)
            assert f.min()>0
            n = rng.binomial(n0,np.minimum(1,f))+rng.poisson(taxa*np.maximum(f-1,0))
            yield k,fam,d,n0,n,f


def historico(r,w):
    a = C.carregar(C7/"validacao/limpo.npz")
    for fam in HIST:
        v = I.interacoes(r,a,w)["int5"] if fam=="int5" else C.carregar(C7/f"validacao/{fam}.npz")
        yield 0,fam,a["d"],a["n"],v["n"],np.broadcast_to(v["f"],v["n"].shape)


def analise():
    import itertools
    t,r,q,w,s = C.dados_base(OUT)
    z,nomes,borda = S.dicionario(t,r,w)
    aj,ajustes,cortes = preparar(t,r,q,w,s,z,borda)
    h = C.carregar(C.H5/"largo.npz")
    _,base,g = M.dicionario(t,r)
    tr = (r["e"]**2)@B.variancias(t,r)
    pasta = OUT/"medidas"
    pasta.mkdir(exist_ok=True)
    chave = E.assinatura(q,z,np.array(cortes),np.array([tr]),s,
                         *[p.read_bytes() for p in (RAIZ/"scripts/c13_selecao.py",
                            RAIZ/"src/transferencia/selecao.py",RAIZ/"src/transferencia/detector.py")])
    E.gravar(OUT/"config.npz",nomes=nomes,cortes=cortes,chave=chave)
    for k,fam,d,n0,n,f in itertools.chain(historico(r,w),simulacoes(t,r,w,z,borda,base,g)):
        dest = pasta/f"{k}_{fam}.npz"
        if dest.exists():
            with np.load(dest) as anterior:
                assert str(anterior["chave"])==chave
                y0 = anterior["y0"]
            continue
        print(k,fam,flush=True)
        n = n.astype(float)
        if fam in ("limpo","nulo"):
            y0 = I.espectros(r,d,n0,np.ones_like(n0),tr)
        dados = dict(y0=y0,chave=chave,amp=np.sqrt((f-1)**2@w))
        p0,x = I.estimar(n,q,w,h,aj)
        dados["x"] = x
        val,beta = [],[]
        for tf,treino,grupos in ajustes:
            v,b = S.medir(S.escores(n,tf,treino),grupos)
            val.append(v)
            beta.append(b)
        val,beta = np.stack(val),np.stack(beta)
        escolhas = []
        for modo,corte,ng in zip(MODOS,cortes,[S.MAPAS,len(nomes)]):
            v = val[:,:,:ng]
            esc = np.where(v.max(2)>corte,v.argmax(2),-1)
            escolhas.append(esc)
            p = D.expandir(n,r,q,w,aj,z,borda,esc,beta)
            sem = (esc<0).all(0)
            np.testing.assert_allclose(p[sem],p0[sem],atol=1.e-9)
            np.testing.assert_allclose(p@w,1.,atol=1.e-10)
            dados[modo+"_x"] = S.atributos(x,p,w,esc)
            dados[modo+"_esc"] = esc.T
            dados[modo+"_rms"] = np.sqrt((p/f-1)**2@w)
            if modo=="regional":
                y = dados["mapas_y"].copy()
                medir = (esc!=escolhas[0]).any(0)
            else:
                y = y0.copy()
                medir = (np.abs(p-1).max(1)>1.e-10) | (n!=n0).any(1)
            if medir.any():
                y[medir] = I.espectros(r,d[medir],n[medir],p[medir],tr)
            dados[modo+"_y"] = y
        E.gravar(dest,**dados)


if __name__=="__main__":
    analise()
