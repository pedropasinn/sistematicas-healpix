"""Placar congelado do HMC calibrado. Referências originais da rodada 4."""
from c8_ambiente import OUT,ROOT
from src.campo.posterior import Modelo
from src.campo.metricas import integrar
import numpy as np
import pandas as pd
from scipy.stats import binomtest


def ler(ns,modelo):
    m=Modelo(ns,modelo)
    linhas=[]
    for f in sorted((OUT/'campo'/f'ns{ns}'/modelo).glob('*_??.npz')):
        fam=f.stem[:-3]
        with np.load(f) as z:
            for j,i in enumerate(z['ids']):
                a,p,q,ay,ap,aa,h,b=z['tr'][:,:,j].T
                assert np.isfinite(z['tr']).all() and b.min()>10
                r=integrar(m,q,p)
                linhas.append(dict(ns=ns,modelo=modelo,familia=fam,i=i,**r,aceite=ay.mean(),
                    ap=ap.mean(),p=p.mean(),sd_p=p.std(),z_pr=z['mu'][j],sd_pr=z['sd'][j],
                    erro_h=abs(h).max(),n=len(p)))
    return linhas


def resumir(t,completo):
    base=pd.read_csv(ROOT/'saidas/c4/ceus.csv')
    linhas=[]
    for (ns,modelo,fam),g in t.groupby(['ns','modelo','familia']):
        ref=base[(base.ns==ns)&(base.modelo=='referencia')].set_index('i')
        x=g.set_index('i').sort_index()
        alvo=8 if fam=='gemeo' else len(ref)
        if completo:
            assert list(x.index)==list(range(alvo))
        sig=ref.A.std()
        r=ref.loc[x.index]
        v=(x.A.mean()-1)/sig
        d=x.A-r.A
        w=x.largura.mean()/r.largura.mean()
        c=x.cobre.mean()
        n=len(g)
        idx=np.random.default_rng(840).integers(n,size=(5000,n))
        def boot(y):
            return y.to_numpy()[idx].mean(1)
        lo,hi=np.quantile(boot(x.largura)/boot(r.largura),[.025,.975])
        ci=binomtest(int(g.cobre.sum()),n).proportion_ci()
        linhas.append(dict(ns=ns,modelo=modelo,familia=fam,n=n,A=x.A.mean(),sigma_ref=sig,
            vies=v,ep_sigma=x.A.sem()/sig,cobertura=c,c_inf=ci.low,c_sup=ci.high,
            custo=w,wlo=lo,whi=hi,largura=x.largura.mean(),desloc=d.mean(),ep=d.sem(),
            p=x.p.mean(),sd_p=x.sd_p.mean(),corr=x['corr'].mean(),aceite=x.aceite.mean(),
            aceite_p=x.ap.mean(),mc=np.linalg.norm(x.ep_mc)/n,
            passa=n>=30 and abs(v)<.2 and .55<=c<=.80 and w<1.2))
    return pd.DataFrame(linhas)


if __name__=='__main__':
    import sys
    completo='--parcial' not in sys.argv
    t=pd.DataFrame([r for ns in (64,128) for m in ('livre','restrito') for r in ler(ns,m)])
    if completo:
        assert len(t)==278 and not t.duplicated(['ns','modelo','familia','i']).any()
    resumo=resumir(t,completo)
    print(resumo.to_string(index=False))
    if completo:
        t.to_csv(OUT/'campo.csv',index=False)
        resumo.to_csv(OUT/'resumo_campo.csv',index=False)
