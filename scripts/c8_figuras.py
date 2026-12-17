"""Resultados da rodada 8 em pontos percentuais e razões de largura."""
from c8_ambiente import OUT, ROOT
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,
    'axes.titleweight':'bold','axes.labelcolor':'#173049','text.color':'#173049',
    'axes.axisbelow':True})
cores=['#194e78','#00857a','#b75a2f','#7b4c83']


def pureza():
    d=pd.read_csv(OUT/'tendencias.csv')
    p=pd.read_csv(OUT/'pureza.csv')
    fig,axs=plt.subplots(1,3,figsize=(11.2,4.4),sharey=True,layout='constrained')
    fig.suptitle('Estrelas entre alvos LRG com espectroscopia DESI DR1',weight='bold',fontsize=15)
    for ax,col,title in zip(axs,['estrelas','EBV','GALDEPTH_Z'],
                            ['Densidade estelar','E(B−V)','Profundidade em z']):
        for i,cor in enumerate(cores,1):
            x=d[(d['bin']==i)&(d.mapa==col)]
            ax.errorbar(x.q+(i-2.5)*.036,x.p*100,yerr=x.ep*100,color=cor,lw=1.5,
                        marker='o',markersize=4,capsize=2,label=f'Bin {i}')
        ax.set_title(title,loc='left')
        ax.set_xticks(range(1,6))
        ax.set_ylim(bottom=0)
        ax.set_xlabel('Quintil por área')
        ax.grid(axis='y',alpha=.19)
    axs[0].set_ylabel('Fração pós-estratificada (%)')
    axs[0].legend(frameon=False,ncol=2,fontsize=9)
    fig.supxlabel('Barras de um erro padrão por blocos de NSIDE 8   •   Quintis em ordem crescente',fontsize=10)
    fig.savefig(OUT/'estrelas.png',dpi=180)
    plt.close(fig)


def impacto():
    df=pd.read_csv(OUT/'resumo_conjunta.csv')
    fig,axs=plt.subplots(1,3,figsize=(11.4,4.4),layout='constrained')
    fig.suptitle('O que se ganha com quatro bins e com a calibração externa',weight='bold',fontsize=15)
    labels=[]
    y=np.array([4,3,1,0])
    for l,(ns,nb) in enumerate([(64,1),(64,4),(128,1),(128,4)]):
        labels.append(f'{ns}  ·  {nb} '+('bin' if nb==1 else 'bins'))
        d=df[(df.ns==ns)&(df.bins==nb)&(df.familia=='aditiva')].set_index('prior')
        for ax,col,f in zip(axs,['largura','sd_p','corr'],[100,100,1]):
            x=d.loc[['cal','sem'],col].values*f
            ax.plot(x,[y[l]]*2,color='#aabcc4',lw=2)
            for a,c,n in zip(x,cores[1:3],['Calibração simulada','Sem calibração']):
                ax.scatter(a,y[l],s=60,facecolor=c,zorder=4,label=n if l==0 else None)
    for ax,t in zip(axs,['Meia largura de A × 100','Desvio de p₁ (p.p.)','Correlação entre A e p₁']):
        ax.set_yticks(y)
        ax.set_yticklabels([])
        ax.set_ylim(-.55,4.55)
        ax.set_title(t,loc='left',fontsize=11)
        ax.set_xlim(left=0)
        ax.grid(axis='y',alpha=.18)
    axs[0].set_yticklabels(labels)
    axs[2].set_xlim(right=1)
    axs[0].legend(frameon=False,loc='center left',fontsize=8.5)
    fig.supxlabel('Família aditiva   •   Mesmo estimador por momentos   •   NSIDE 64 e 128',fontsize=10)
    fig.savefig(OUT/'ganho.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    impacto()
    if (OUT/'pureza.csv').exists():
        pureza()
