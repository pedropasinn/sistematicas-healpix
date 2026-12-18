"""Tempos dos ciclos retidos da A100 e evolução temporal, usando os arquivos originais."""
from pathlib import Path
import numpy as np
import pandas as pd
from c11_diagnostico import arquivos, resumir

root=Path(__file__).resolve().parents[1]
out=root/'saidas/c11'
c8=root/'saidas/c8/a100'


def longas():
    df=pd.read_csv(out/'ceus.csv')
    groups=[]
    for prior,nome in [('misto','c8.log'),('calibrado','c8_cal.log')]:
        raw=[]
        for line in (c8/nome).read_text().splitlines():
            col=line.split()
            if col and col[0] in ('64','128','256') and col[5]=='s':
                ns,fam,i,k,n,_,sec=col[:7]
                assert int(n)==24
                raw.append(dict(ns=int(ns),fam=fam,i=int(i),k=int(k),s=float(sec)))
        t=pd.DataFrame(raw)
        assert len(t)==258*24 and not t.duplicated(['ns','fam','i','k']).any()
        tempo=t[t.k>4].groupby(['ns','fam','i']).s.sum()
        for _,r in df[df.prior==prior].iterrows():
            ns,fam,i=int(r.ns),r.fam,int(r.i)
            with np.load(c8/prior/f'ns{ns}/livre'/prior/f'{fam}_{i:02d}.npz') as f:
                A=f['tr'][:,:,0]
            dur=tempo[ns,fam,i]
            groups.append(dict(ns=ns,prior=prior,fam=fam,i=i,metodo='c8',retidos=len(A),
                 segundos=dur,**{f'A{j}':b.mean() for j,b in enumerate(np.array_split(A,4))},
                 **{f'por_s_{k}':r['bulk_'+k]/dur for k in ('A','p','efetiva')},
                 **{k:r[k] for k in ('A','p','bulk_A','bulk_p','bulk_efetiva','rh_A','rh_p','rh_efetiva')}))
    return pd.DataFrame(groups)


def novas(pasta):
    rows=[]
    for nome,z in arquivos(pasta):
        import json
        cfg=json.loads(str(z['config']))
        for N in sorted({cfg['retidos'],min(2000,cfg['retidos'])}):
            d={k:z[k] for k in ('colunas','config','tempos','tr')}
            cfg1=dict(cfg,retidos=N)
            d['config']=json.dumps(cfg1)
            d['tr']=d['tr'][:N]
            d['tempos']=d['tempos'][:(cfg['aquecimento']+N)//cfg['bloco']]
            rows.append(resumir(d))
    return pd.DataFrame(rows)


def main():
    x=longas()
    x.to_csv(out/'a100_c8.csv',index=False)
    print(x[(x.ns==256)&(x.fam=='limpo')].groupby('prior')[['A0','A1','A2','A3']].mean())
    for pasta in ['orbita_a100','a100']:
        t=novas(out/pasta)
        if len(t):
            t.to_csv(out/f'{pasta}_c11.csv',index=False)
            x=pd.concat([x,t],ignore_index=True)
    rows=[]
    for key,d in x.groupby(['ns','fam','prior','metodo','retidos']):
        assert not d.duplicated(['i']).any()
        rows.append(dict(zip(('ns','fam','prior','metodo','retidos'),key),n=len(d),
             bons_A=(d.rh_A<1.01).sum(),bons_p=(d.rh_p<1.01).sum(),
             bons_ambos=((d.rh_A<1.01)&(d.rh_p<1.01)).sum(),
             bons_efetiva=(d.rh_efetiva<1.01).sum(),A=d.A.mean(),p=d.p.mean(),
             **{k:d[k].median() for k in ('bulk_A','bulk_p','por_s_A','por_s_p','por_s_efetiva','segundos')}))
    res=pd.DataFrame(rows)
    res.to_csv(out/'a100_resumo.csv',index=False)
    print(res[res.fam=='aditiva'].round(5).to_string(index=False))


if __name__=='__main__':
    main()
