"""Tempos dos ciclos retidos da A100 e evolução temporal, usando os arquivos originais."""
from pathlib import Path
import hashlib
import json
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
    hashes={}
    for nome,z in arquivos(pasta):
        cfg=json.loads(str(z['config']))
        ns=cfg['ns']
        if ns not in hashes:
            path=out/'entrada/nativo.npz' if ns==256 else c8.parent/f'entrada/ns{ns}.npz'
            hashes[ns]=hashlib.sha256(path.read_bytes()).hexdigest()
        assert cfg['sha']==hashes[ns],nome
        assert cfg['modelo']=='livre' and cfg['cadeias']==4 and cfg['aquecimento']==400,nome
        assert cfg['metodo']==('harmonico' if ns==256 else 'orbita'),nome
        assert len(z['tempos'])*cfg['bloco']==cfg['aquecimento']+cfg['retidos'],nome
        assert np.all(z['tempos']>0) and len(z['tr'])==cfg['retidos'],nome
        for N in sorted({cfg['retidos'],min(2000,cfg['retidos'])}):
            d={k:z[k] for k in ('colunas','config','tempos','tr')}
            cfg1=dict(cfg,retidos=N)
            d['config']=json.dumps(cfg1)
            d['tr']=d['tr'][:N]
            d['tempos']=d['tempos'][:(cfg['aquecimento']+N)//cfg['bloco']]
            rows.append(resumir(d))
    compacto=pasta/'resumo_compacto.csv'
    if not rows and compacto.exists():
        # A transferência da segunda execução só preservou o resumo a quatro casas.
        # 4.000 retidos por cadeia conforme comando e confirmação da A100.
        df=pd.read_csv(compacto)
        assert (df.fam=='aditiva').all() and (df.prior=='misto').all() and (df.metodo=='orbita').all()
        assert len(df)==82 and df.cobre.isin([0,1]).all() and not df.isna().any().any()
        for ns,n in ((64,50),(128,32)):
            assert sorted(df[df.ns==ns].i)==list(range(n))
        for k in ('A','p'):
            assert (df['bulk_'+k]>0).all() and (df.segundos>0).all()
            # Os três termos foram arredondados independentemente a 10^-4.
            taxa=df['por_s_'+k]
            residual=abs(df['bulk_'+k]-taxa*df.segundos)
            assert (residual<=.00005001*(1+taxa+df.segundos)).all()
        return df.assign(retidos=4000,fonte='resumo_compacto.csv',
                         rh_efetiva=np.nan,bulk_efetiva=np.nan)
    df=pd.DataFrame(rows)
    if len(df):
        assert not df.duplicated(['ns','fam','i','prior','metodo','retidos']).any()
        if (pasta/'resumo.csv').exists():
            anterior=pd.read_csv(pasta/'resumo.csv')
            key=['ns','fam','prior','i','retidos']
            novo=df.set_index(key)
            anterior=anterior.set_index(key)
            for k in ['A','p','rh_A','rh_p','lo','hi','largura']:
                np.testing.assert_allclose(novo.loc[anterior.index,k],anterior[k],equal_nan=True)
    return df


def contrastes(x):
    """Compara as mesmas sementes e prior em C8 e C11. Nenhuma exclusão por R-hat."""
    rows=[]
    for (ns,fam,prior,met,N),g in x[x.metodo!='c8'].groupby(['ns','fam','prior','metodo','retidos']):
        b=x[(x.metodo=='c8')&(x.ns==ns)&(x.fam==fam)&(x.prior==prior)].set_index('i')
        t=g.set_index('i').sort_index()
        b=b.loc[t.index]
        n=len(b)
        completo=list(t.index)==list(range({64:50,128:32,256:4}[ns]))
        idx=np.random.default_rng([ns,1105]).integers(n,size=(10000,n))
        row=dict(ns=ns,fam=fam,prior=prior,metodo=met,retidos=N,n=n,completo=completo,
                 antigo=b.A.mean(),novo=t.A.mean(),cobertura=t.cobre.mean(),largura=t.largura.mean(),
                 bons_A=(t.rh_A<1.01).sum(),bons_p=(t.rh_p<1.01).sum(),
                 bons_ambos=((t.rh_A<1.01)&(t.rh_p<1.01)).sum())
        for param in ['A','p']:
            gain=t['por_s_'+param]/b['por_s_'+param]
            row['ganho_'+param]=gain.median()
            row['antes_'+param]=b['por_s_'+param].median()
            row['depois_'+param]=t['por_s_'+param].median()
            row['pior_'+param]=t['rh_'+param].max()
            row['delta_'+param]=(t[param]-b[param]).mean()
            for k,v in [('ganho',np.median(gain.to_numpy()[idx],1)),
                        ('delta',(t[param]-b[param]).to_numpy()[idx].mean(1))]:
                row[k+'_'+param+'_lo'],row[k+'_'+param+'_hi']=np.quantile(v,[.025,.975])
        rows.append(row)
    head=['# Acompanhamento da A100 · Rodada 11','',
          'Os resultados abaixo são calculados por `scripts/c11_a100.py` nos arquivos depositados. '
          'Cada linha compara os mesmos IDs e o mesmo prior. As taxas são medianas do ESS central por segundo de amostragem retida. '
          'A coluna conjunta exige R̂ < 1,01 em A e em p. A meta de 95% só pode ser avaliada com o lote completo de 64 ou 128. '
          'Em 64 e 128, o núcleo conjunto tem somente o resumo compacto de 4.000 passos por cadeia. '
          'C8 e o harmônico em 256 têm traços completos com 2.000 passos por cadeia.','',
          '| NSIDE | Família | Prior | Método | Retidos | Céus | A C8 | A C11 | R̂ A e p | ESS/s A antes → depois | ESS/s p antes → depois |',
          '|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        head.append('| {ns} | {fam} | {prior} | {metodo} | {retidos} | {n} | {antigo:.5f} | {novo:.5f} | '
                    '{bons_ambos}/{n} | {antes_A:.1f} → {depois_A:.1f} | {antes_p:.1f} → {depois_p:.1f} |'.format(**r))
    if rows:
        pd.DataFrame(rows).to_csv(out/'a100_pareado.csv',index=False)
        head.extend(['','[Contrastes pareados e intervalos de bootstrap](a100_pareado.csv)'])
    else:
        head.extend(['','Aguardando os traços novos. Os 516 traços de C8 já estão no [resumo](a100_resumo.csv).'])
    (out/'A100.md').write_text('\n'.join(head)+'\n')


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
             bons_efetiva=(d.rh_efetiva<1.01).sum() if d.rh_efetiva.notna().all() else np.nan,
             A=d.A.mean(),p=d.p.mean(),
             **{k:d[k].median() for k in ('bulk_A','bulk_p','por_s_A','por_s_p','por_s_efetiva','segundos')}))
    res=pd.DataFrame(rows)
    contrastes(x)
    res.to_csv(out/'a100_resumo.csv',index=False)
    print(res[res.fam=='aditiva'].round(5).to_string(index=False))


if __name__=='__main__':
    main()
