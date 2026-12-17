"""Compara um e quatro bins nos mesmos céus e com a mesma estatística."""
from c8_ambiente import OUT, ROOT
import healpy as hp
import numpy as np
import pandas as pd
from src.campo.momentos_multi import Momentos, ajustar
from src.campo.dados import MOCKS,FAMILIAS
from src.campo.posterior import Modelo
from src.campo.segundo_momento import gemeo
from src.dados import carregar_tabela


def variancias(ns,cg):
    """Diagonal exata do contraste reagrupado por área, incluindo máscara."""
    with np.load(MOCKS/'geometria.npz') as z:
        h,f=z['hpix'],z['fpix']
    m=(256//ns)**2
    nest=hp.ring2nest(256,h)
    pais,inv=np.unique(nest//m,return_inverse=True)
    w=np.zeros((len(pais),m))
    w[inv,nest%m]=f/np.bincount(inv,f)[inv]
    ang=np.linspace(0.,.15,20001)
    xi=np.expm1(np.polynomial.legendre.legval(np.cos(ang),cg.T*((2*np.arange(768)+1)/(4*np.pi))[:,None]))
    res=[]
    for i in range(0,len(pais),2000):
        idx=(pais[i:i+2000,None]*m+np.arange(m)).ravel()
        xyz=np.column_stack(hp.pix2vec(256,idx,nest=True)).reshape(-1,m,3)
        th=np.arccos(np.clip(xyz@xyz.transpose(0,2,1),-1,1))
        assert th.max()<ang[-1]
        w0=w[i:i+2000]
        res.append(np.array([np.einsum('bi,bij,bj->b',w0,np.interp(th,ang,r),w0) for r in xi]))
    return np.concatenate(res,axis=1)


def construir(ns):
    m=Modelo(ns,'livre')
    with np.load(OUT/'multi/teoria.npz') as f:
        rates,cg=f['rates'],f['cg']
    v=variancias(ns,cg)
    np.testing.assert_allclose(v[0],np.expm1(m.v),rtol=1.e-5)
    np.savez(OUT/f'multi/v{ns}.npz',v=v)
    bloco=hp.ring2nest(ns,m.h)//(ns//8)**2
    X=m.X[:,1:]  # B-splines já contêm o intercepto
    razoes=rates[0]/rates
    with np.load(ROOT/f'saidas/c4/ns{ns}/dados.npz') as f:
        inv=f['inv']
    with np.load(MOCKS/'geometria.npz') as f:
        fp=f['fpix']
    t=carregar_tabela(1)
    s=np.column_stack([np.bincount(inv,fp*v)/np.bincount(inv,fp) for v in t['s'].T])
    linear=np.c_[np.ones(len(s)),(s-s.mean(0))/s.std(0)]
    reais=np.load(OUT/f'multi/real{ns}.npz')['real']
    for k,r in enumerate(razoes):
        path=OUT/f'multi/estat{ns}_{k}.npz'
        if path.exists():
            continue
        campo=Momentos(m.e/r,v[k],m.g,X,bloco)
        nulo=Momentos(m.e/r,v[k],m.g,np.ones((len(s),1)),bloco)
        proj=Momentos(m.e/r,v[k],m.g,linear,bloco)
        linhas={'real':campo.medir(reais[k],r),'projecao':proj.medir(reais[k],r)}
        for i in range(50 if ns==64 else 32):
            with np.load(OUT/f'multi/ceu{i:02d}.npz') as f:
                n=f[f'n{ns}'][k]
            if k==0:
                np.testing.assert_array_equal(n,m.n[:,i,:].T)
                linhas[f'gemeo{i}']=campo.medir(gemeo(m,inv,fp,i),r)
            linhas[f'nulo{i}']=nulo.medir(n[0],r)
            for j,fam in enumerate(FAMILIAS):
                linhas[f'{fam}{i}']=campo.medir(n[j],r)
        np.savez(path,**linhas)
        print('Momentos',ns,k+1,flush=True)


def analisar(ns):
    prior=pd.read_csv(OUT/'entrada/prior.csv').set_index(['familia','i'])
    arquivos=[np.load(OUT/f'multi/estat{ns}_{k}.npz') for k in range(4)]
    saida=[]
    for fam in ('nulo',*FAMILIAS,'gemeo'):
        for i in range(50 if ns==64 else 32):
            for nb in ([1] if fam=='gemeo' else [1,4]):
                t=np.concatenate([arq[f'{fam}{i}'] for arq in arquivos[:nb]],axis=1)
                casos={'nulo':None} if fam=='nulo' else {'sem':None,'cal':prior.loc[(fam,i),['mu','sd']]}
                if fam!='nulo' and ('real',0) in prior.index:
                    casos['literal']=prior.loc[('real',0),['mu','sd']]
                for chave,pr in casos.items():
                    z=ajustar(t,None if pr is None else tuple(pr),fixar=fam=='nulo')
                    saida.append(dict(ns=ns,bins=nb,prior=chave,familia=fam,i=i,**z))
    for arq in arquivos:
        arq.close()
    return pd.DataFrame(saida)


def resumir(df):
    linhas=[]
    for (ns,nb,fam,pr),g in df.groupby(['ns','bins','familia','prior']):
        r=df[(df.ns==ns)&(df.bins==nb)&(df.prior=='nulo')].set_index('i')
        a=g.set_index('i')
        dif=a.A-r.A
        v=(g.A.mean()-1)/r.A.std()
        cob=g.cobre.mean()
        custo=g.largura.mean()/r.largura.mean()
        linhas.append(dict(ns=ns,bins=nb,familia=fam,prior=pr,n=len(g),A=g.A.mean(),
           sigma_ref=r.A.std(),vies=v,cobertura=cob,custo=custo,largura=g.largura.mean(),
           desloc=dif.mean(),ep=dif.sem(),p=g.p.mean(),sd_p=g.sd_p.mean(),disp_p=g.p.std(),
           corr=g['corr'].mean(),passa=abs(v)<.2 and .55<=cob<=.80 and custo<1.2))
    return pd.DataFrame(linhas)


if __name__=='__main__':
    for ns in (64,128):
        if not all((OUT/f'multi/estat{ns}_{k}.npz').exists() for k in range(4)):
            construir(ns)
    t=pd.concat([analisar(64),analisar(128)])
    t.to_csv(OUT/'conjunta.csv',index=False)
    r=resumir(t)
    r.to_csv(OUT/'resumo_conjunta.csv',index=False)
    print(r.to_string(index=False))
