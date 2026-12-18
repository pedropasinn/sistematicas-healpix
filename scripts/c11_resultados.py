"""Tempos pareados, ganho de mistura, piloto harmônico e gráficos do relatório."""
from pathlib import Path
import numpy as np
import pandas as pd
from c11_diagnostico import arquivos,resumir,diagnostico

out=Path(__file__).resolve().parents[1]/'saidas/c11'


def comparar():
    t=pd.concat([pd.read_csv(out/f'tempo{ns}.csv') for ns in (64,128)])
    t=t[t.bloco>=0].groupby(['ns','metodo'])[['n','parede','cpu']].sum()
    df=pd.DataFrame([resumir(z) for _,z in arquivos(out/'gpu')])
    df=df.sort_values(['ns','metodo','i'])
    for k in ('cpu','parede'):
        df[k]=[t.loc[(r.ns,r.metodo),k]*r.retidos/t.loc[(r.ns,r.metodo),'n'] for r in df.itertuples()]
        for a in ('A','p'):
            df[k+'_'+a]=df['bulk_'+a]/df[k]
    df.to_csv(out/'benchmark.csv',index=False)
    pares=df[df.duplicated(['i','ns'],keep=False)]
    res=[]
    for (ns,metodo),g in pares.groupby(['ns','metodo']):
        res.append(dict(ns=ns,metodo=metodo,n=len(g),bons_A=(g.rh_A<1.01).sum(),
            bons_p=(g.rh_p<1.01).sum(),bons_ambos=((g.rh_A<1.01)&(g.rh_p<1.01)).sum(),
            max_A=g.rh_A.max(),max_p=g.rh_p.max(),A=g.A.mean(),p=g.p.mean(),
            **{k:g[k].median() for k in ['bulk_A','bulk_p','tail_A','tail_p','bulk_efetiva',
                'parede','parede_A','parede_p','cpu_A','cpu_p','por_s_A','por_s_p','corr']}))
    r=pd.DataFrame(res)
    print(r.round(5).to_string(index=False))
    r.to_csv(out/'mistura.csv',index=False)


def piloto():
    outrows=[]
    for f in sorted(out.glob('harm_*.csv')):
        if f.stem.endswith('_teste'):
            continue
        t=pd.read_csv(f)
        t=t[t.i>=0]
        if len(t)<10:
            continue
        ess=diagnostico(t.A.to_numpy()[:,None])[1]
        outrows.append(dict(arquivo=f.name,n=len(t),A=t.A.mean(),sd=t.A.std(),p=t.p.mean(),
            aceite=t.aceite.mean(),escala=t.escala.mean(),ess=ess,ep=t.A.std()/np.sqrt(ess),
            metade1=t.A.iloc[:len(t)//2].mean(),metade2=t.A.iloc[len(t)//2:].mean()))
    df=pd.DataFrame(outrows)
    print(df.to_string(index=False))
    df.to_csv(out/'piloto.csv',index=False)


def figuras():
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                        'axes.titleweight':'bold','axes.titlelocation':'left'})
    cores=['#005F73','#CA4E13','#5645A6']
    fig,ax=plt.subplots(1,3,figsize=(13,3.9),layout='constrained')
    f=pd.read_csv(out/'ns256/fixo.csv')
    for c,init,label in zip(cores,['c8','verdade'],['Início C8','Campo verdadeiro']):
        t=f[f.inicio==init]
        ax[0].plot(t.passo,t['var'],color=c,label=label)
    ax[0].set(xlabel='Passo com a = 1 e p = 0',ylabel='Variância / nominal',title='A   Memória do início')
    ax[0].legend(frameon=False,loc='lower right')
    t=pd.read_csv(out/'traco.csv')
    v=.12161006467398394
    for c,m in zip(cores,[5,10,20]):
        u=t[t.m==m]
        f=[0.,.3,1.,3.]
        vals=np.expm1(v*u[['a_'+str(k) for k in f]].to_numpy())/np.expm1(v)
        ax[1].errorbar(f,vals.mean(0),yerr=vals.std(0,ddof=1)/np.sqrt(len(vals)),color=c,
                        marker='o',ms=4,label=f'{m} vizinhos')
    ax[1].axhline(1,color='.5',ls=':',lw=1)
    ax[1].set(xlabel='Ruído relativo f',ylabel='A no escore gaussiano',title='B   Aproximação local')
    ax[1].legend(frameon=False,loc='upper right')
    t=pd.read_csv(out/'bandas.csv')
    for c,ns in zip(cores,(64,128,256)):
        u=t[(t.ns==ns)&(t.lmin<360)&((t.lmax-t.lmin)<100)]
        ax[2].errorbar((u.lmin+u.lmax)/2,u.gaia,yerr=u.dp,marker='o',ms=4,color=c,label=f'NSIDE {ns}')
    ax[2].axhline(1,color='.5',ls=':',lw=1)
    ax[2].set(xlabel='Multipolo ℓ',ylabel='Dados / média dos mocks',title='C   Bin 1 em bandas comuns')
    ax[2].legend(frameon=False)
    for a in ax:
        a.grid(axis='y',color='.92')
        a.set_axisbelow(True)
    fig.savefig(out/'diagnostico.png',dpi=175)
    plt.close(fig)


if __name__=='__main__':
    comparar()
    piloto()
    figuras()
