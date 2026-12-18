"""Injeções em 256 e projeção das respostas antes de formar autos e cruzados."""
import numpy as np
from scipy.special import expit
from src.fnl import PAIRS
from src.fnl.rodada12 import OUT,arquivo
from src.fnl.ceus import campos


def modelos(t):
    f=t["fpix"]
    def media(y):
        return np.average(y,weights=f,axis=0)
    def std(y):
        u=y-media(y)
        return u/np.sqrt(media(u*u))
    s=std(t["s"][:,:16])
    x=dict(zip(t["nomes"],s.T))
    e=x["EBV"]
    d=x["GALDEPTH_Z"]
    z=x["PSFSIZE_Z"]
    psf=[x["PSFSIZE_"+b] for b in "GRZ"]
    E,D,Z=(np.clip(v,-4,4) for v in (e,d,z))
    h=np.log(.85+.15*expit(3*(D+.5)))
    w=.025*Z*D
    def resposta(a):
        v=np.exp(a*(a*h-.04*E+(2-a)*w))
        return v/media(v)
    binaria=np.column_stack([resposta(a) for a in (.7,.9,1.1,1.3)])
    # Contraste sintético adicional da classe de C10, mesma amplitude, bandas distintas.
    def produto(i,v):
        a=np.tanh(2*(e+.45*(-1)**i))
        b=np.tanh(2*(v-.45*(-1)**(i//2)))
        return (a-media(a))*(b-media(b))
    inter=np.column_stack([1+.05*std(produto(i,v)) for i,v in enumerate(psf+[z])])
    assert inter.min()>0
    inj={"distinta":binaria,"interacao":inter}
    for y in inj.values():
        np.testing.assert_allclose(media(y),1,atol=1.e-10)
    pares=[e*v for v in psf]
    diag=[v*v for v in s.T]
    prof=[d*d,d*z,z*z]
    # Controles informados pela lei injetada, separados da escolha externa de C10.
    expan={"p18":[],"pares":pares,"pares_diag":pares+[v*v for v in [e,*psf]],
           "diag":diag,"diag_pares":diag+pares,"prof":prof,"pares_prof":pares+prof,
           "todos":diag+pares+[d*z],"lei":[h,w,E],
           "tanh":[produto(i,v) for i in range(4) for v in psf]}
    # Diagnóstico posterior. Duas transições suaves de profundidade e os produtos de C10.
    expan["mista"]=prof+[np.tanh(2*(d+c)) for c in (-.45,.45)]+expan["tanh"]
    return inj,expan


def arquivo_inj(i):
    return OUT/f"injetados/{i}.npz"


def simular(t,g,teo,inj,i):
    """Recupera os campos da reserva e preserva o acoplamento Poisson com cada limpo."""
    arq=arquivo_inj(i)
    if arq.exists():
        return
    with np.load(arquivo(i)) as a:
        n=a["n"]
        taxa=a["taxa"]
    j=g[64]["inv"]
    def soma(y):
        return np.bincount(j,y)
    ys={k:np.empty_like(n) for k in inj}
    for b,delta in enumerate(campos(t,i,teo,False)):
        lam=t["fpix"]*t["taxa"][b]*(1+delta)
        mu=soma(lam)
        np.testing.assert_allclose(mu,taxa[:,b],rtol=1e-6)
        for l,(k,v) in enumerate(inj.items()):
            F=v[:,b]
            rng=np.random.default_rng([i,b,1212,l])
            prob=(soma(lam*np.minimum(1,F))/mu).clip(0,1)
            extra=soma(lam*np.maximum(F-1,0))
            y=rng.binomial(n[:,b],prob)+rng.poisson(extra)
            assert y.max()<65536
            ys[k][:,b]=y
    tmp=arq.with_suffix(".part.npz")
    np.savez(tmp,seed=i,**ys)
    tmp.replace(arq)


class Projecoes:
    """Bases ortonormais na métrica de área. Compartilha uma transformação por céu."""
    def __init__(self,b,expan):
        self.b=b
        self.bases={}
        self.shot={}
        f=b.f
        raiz=np.sqrt(f[:,None])
        for nome,termos in expan.items():
            extra=[b.r["media"](v) for v in termos]
            x=np.column_stack([b.r["s"],*extra])
            x-=np.average(x,axis=0,weights=f)
            q,r=np.linalg.qr(raiz*x)
            assert np.linalg.cond(r)<1.e9
            X=q/raiz
            h=b.alm(f[:,None]*X)
            tr=np.array([np.sum(abs(h[s])**2)/nn for s,nn in zip(b.sel,b.nl)])
            self.bases[nome]=X,h
            self.shot[nome]=b.N["bruto"]-tr[:,None]*np.diag(1/b.mu)[tuple(PAIRS.T)]
            if nome in ("p18","pares","todos"):
                self.shot[nome+"_comum"]=b.N["bruto"]-tr[:,None]/b.mu.sum()
        np.testing.assert_allclose(self.shot["p18"],b.N["p18"],rtol=1e-10)
        np.testing.assert_allclose(self.shot["p18_comum"],b.N["c18"],rtol=1e-10)

    def medir(self,n):
        b=self.b
        y=n.transpose(1,0,2).reshape(len(b.f),-1)/np.tile(b.mu,len(n))
        y-=b.f[:,None]*(y.sum(0)/b.f.sum())
        a=b.alm(y)
        res={}
        for nome,(X,h) in self.bases.items():
            beta=X.T@y
            res[nome]=b.pot(a-h@beta)-self.shot[nome]
            k=nome+"_comum"
            if k in self.shot:
                bc=np.average(beta.reshape(len(beta),-1,4),weights=b.mu,axis=-1)
                res[k]=b.pot(a-h@np.repeat(bc,4,axis=1))-self.shot[k]
        return res
