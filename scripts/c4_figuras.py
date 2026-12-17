"""Gera os painéis da rodada 4 a partir dos CSVs validados."""
from c4_rodar import OUT
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

AZUL, LARANJA, VERDE = '#23598a', '#b94a28', '#08766c'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                     'text.color':'#173049','axes.labelcolor':'#173049',
                     'axes.titleweight':'bold','font.size':10,'axes.axisbelow':True})


def criterios(t):
    t = t[t.modelo!='referencia'].sort_values(['ns','modelo','familia'],
                                             ascending=[True,False,False])
    fig, axs = plt.subplots(1, 3, figsize=(12.2, 4.5), layout='constrained')
    fig.suptitle('Amplitude cosmológica   /   critérios por família', weight='bold', fontsize=15)
    y = np.arange(len(t))[::-1]
    rotulos = {'nao_linear':'Não linear','aditiva':'Aditiva','limpo':'Limpo'}
    extras = {'principal':'', 'variancia':' · F estelar, contínuo',
              'sobreposicao':' · F estelar'}
    textos = [f'{ns}   {rotulos[f]}' + extras[tag]
              for ns,f,tag in zip(t.ns,t.familia,t.nome)]
    for ax in axs:
        ax.set_ylim(-.7,len(t)-.3)
        ax.set_yticks(y)
        ax.grid(axis='y',alpha=.18)
        ax.tick_params(axis='y',length=0)
        ax.set_yticklabels([])
    axs[0].set_yticklabels(textos)
    for j,(nome, titulo, a, b) in enumerate([
        ('vies_sigma','Viés / σ de referência',-.2,.2),
        ('cobertura','Cobertura de 68%',.55,.8),
        ('custo','Largura / referência',0.,1.2)]):
        ax = axs[j]
        ax.axvspan(a,b,color='#d7eee5')
        ax.set_title(titulo, pad=14)
        for yy, (_, row) in zip(y, t.iterrows()):
            x = row[nome]
            cor = VERDE if a < x < b or (j==1 and x in [a,b]) else LARANJA
            esq,dir = [(1.96*row.ep_sigma,1.96*row.ep_sigma),
                       (x-row.c_inf,row.c_sup-x),(x-row.wlo,row.whi-x)][j]
            ax.errorbar(x,yy,xerr=[[esq],[dir]],fmt='o',ms=6,color=cor,lw=1.3,capsize=3)
        if j==0:
            ax.axvline(0,color='0.5',lw=.8)
        if j==1:
            ax.xaxis.set_major_formatter(PercentFormatter(1,0))
            ax.set_xlim(min(.18,t.c_inf.min()-.02),1.)
        if j==2:
            ax.set_xlim(.88,max(1.35,t.whi.max()+.1))
            ax.axvline(1,color='0.5',lw=.8)
    fig.supxlabel('Faixa verde = alvo    •    Barras de 95% entre céus    •    NSIDE 64 e 128', fontsize=10)
    fig.savefig(OUT/'criterios.png',dpi=170)
    plt.close(fig)


def gemeos():
    fig, axs = plt.subplots(1,2,figsize=(10,4.8),layout='constrained', sharex=True,sharey=True)
    fig.suptitle('Mesma densidade média, variâncias diferentes', weight='bold', fontsize=15)
    for ax, ns in zip(axs,[64,128]):
        dados = pd.read_csv(OUT/f'gemeos{ns}.csv')
        for fam,cor,nome in [('aditiva',AZUL,'Intrusos'),('gemeo',LARANJA,'Completude')]:
            t = dados[dados.familia==fam]
            ax.scatter(t.p_media*100,t.p_var*100,c=cor,s=20,alpha=.60,label=nome)
            ax.scatter(t.p_media.mean()*100,t.p_var.mean()*100,marker='D',s=86,c=cor,
                       edgecolors='white',lw=1.4)
        ax.grid(alpha=.13)
        for val in (0,3):
            ax.axhline(val,c='0.55',ls='--',lw=.8)
        ax.axvline(3,c='0.55',ls='--',lw=.8)
        ax.set_title(f'NSIDE {ns}   ·   {len(t)} pares',loc='left')
        ax.set_xlabel('Coeficiente estelar na média (%)')
    axs[0].set_ylabel('Fração inferida pela variância (%)')
    axs[1].legend(frameon=False,loc='lower right',fontsize=9)
    fig.supxlabel('Cada ponto representa um céu. Os losangos indicam as médias.',fontsize=10)
    fig.savefig(OUT/'gemeos.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    criterios(pd.read_csv(OUT/'resumo.csv'))
    gemeos()
