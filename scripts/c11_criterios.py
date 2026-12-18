"""Audita C8 via NPZ/ZIP ou CSV por céu, sem substituir referência ou corrigi-la."""
from pathlib import Path
import argparse
import hashlib
import zipfile
import io
import numpy as np
import pandas as pd
from c11_diagnostico import arquivos,resumir

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'saidas/c11'
C8=ROOT/'saidas/c8'
TAM={64:50,128:32,256:4}
FAM=('limpo','nao_linear','aditiva')
PRI=('misto','calibrado')
CHAVE=['ns','prior','fam','i']


def ler(pasta):
    soma={ns:hashlib.sha256((C8/f'entrada/ns{ns}.npz').read_bytes()).hexdigest() for ns in TAM}
    cal=pd.read_csv(C8/'entrada/prior.csv').set_index(['familia','i'])
    rows=[]
    for nome,z in arquivos(pasta):
        import json
        c=json.loads(str(z['config']))
        if c['modelo']!='livre' or c['fam'] not in FAM or c['prior'] not in PRI:
            continue
        ns=c['ns']
        assert c['sha']==soma[ns],(nome,c['sha'],soma[ns])
        assert c['retidos']==2000 and c['aquecimento']==400 and c['cadeias']==4
        if c['prior']=='calibrado':
            row=cal.loc[c['fam'],c['i']]
            np.testing.assert_allclose([c['mu'],c['sd']],[row.mu,row.sd])
        r=resumir(z)
        assert r['metodo']=='c8'
        rows.append(dict(**r,fonte='NPZ'))
    csv=[]
    for arq in pasta.rglob('*.csv'):
        if 'resumo' in arq.name:
            csv.append(pd.read_csv(arq))
    for arq in pasta.rglob('*.zip'):
        with zipfile.ZipFile(arq) as z:
            for name in z.namelist():
                if name.endswith('.csv') and 'resumo' in name:
                    csv.append(pd.read_csv(io.BytesIO(z.read(name))))
    for df in csv:
        if not set(CHAVE).issubset(df):
            continue
        for r in df.to_dict('records'):
            if r['modelo']=='livre' and r['fam'] in FAM and r['prior'] in PRI:
                assert r['retidos']==2000 and r['cadeias']==4
                rows.append(dict(**r,fonte='CSV'))
    if not rows:
        raise FileNotFoundError('Faltam NPZ ou resumos individuais C8')
    df=pd.DataFrame(rows)
    for chave,d in df.groupby(CHAVE):
        for k in ['A','lo','hi','largura','p','rh_A','cobre']:
            assert np.allclose(d[k],d[k].iloc[0],atol=1e-7), (chave,k)
    df=df.drop_duplicates(CHAVE).sort_values(CHAVE)
    np.testing.assert_array_equal((df.lo<=1)&(df.hi>=1),df.cobre)
    np.testing.assert_allclose(df.largura,(df.hi-df.lo)/2)
    for k in ('bulk_A','bulk_p','tail_A','tail_p','rh_efetiva','bulk_efetiva','corr'):
        if k not in df:
            df[k]=np.nan
    return df


def resumo(df,parcial=False):
    ref=pd.read_csv(ROOT/'saidas/c4/ceus.csv')
    ref=ref[(ref.nome=='principal')&(ref.modelo=='referencia')&(ref.familia=='limpo')]
    rows=[]
    dif=[]
    faltam=[]
    for ns,n in TAM.items():
        # Um sorteio de índices por resolução, comum às três famílias e aos dois priors.
        ix=np.random.default_rng([1103,ns]).integers(n,size=(10000,n))
        def media(v):
            return np.asarray(v)[ix].mean(1)
        def ci(campo,v):
            l,h=np.quantile(v,[.025,.975])
            return {campo+'_lo':l,campo+'_hi':h}
        def lote(pri,fam):
            d=df[(df.ns==ns)&(df.prior==pri)&(df.fam==fam)].set_index('i').sort_index()
            return d if list(d.index)==list(range(n)) else None
        for pri in PRI:
            clean=lote(pri,'limpo')
            for fam in FAM:
                d=lote(pri,fam)
                if d is None or clean is None:
                    faltam.append((ns,pri,fam))
                    continue
                r=ref[ref.ns==ns].set_index('i').sort_index() if ns<256 else clean
                assert list(r.index)==list(range(n))
                sig=r.A.std()
                bias=(d.A.mean()-1)/sig
                custo=d.largura.mean()/r.largura.mean()
                cob=d.cobre.mean()
                corr=d['corr'].mean()
                claro=ns<256 and n>=30
                passa=claro and abs(bias)<.2 and .55<=cob<=.80 and custo<1.2
                extra={}
                for key in ['bulk_A','bulk_p','tail_A','tail_p','rh_efetiva','bulk_efetiva']:
                    extra[key]=d[key].dropna().median() if d[key].notna().any() else np.nan
                rows.append(dict(ns=ns,prior=pri,fam=fam,n=n,ref='C4' if claro else 'interna',
                    A=d.A.mean(),sigma_ref=sig,vies=bias,**ci('vies',(media(d.A)-1)/sig),
                    cobertura=cob,**ci('cob',media(d.cobre)),custo=custo,
                    **ci('custo',media(d.largura)/media(r.largura)),largura=d.largura.mean(),
                    vs_limpa=d.largura.mean()/clean.largura.mean(),desloc=(d.A-r.A).mean(),
                    **ci('desloc',media(d.A-r.A)),p=d.p.mean(),corr=corr,
                    bons_A=(d.rh_A<1.01).sum(),bons_p=(d.rh_p<1.01).sum(),
                    bons_ambos=((d.rh_A<1.01)&(d.rh_p<1.01)).sum(),max_A=d.rh_A.max(),
                    max_p=d.rh_p.max(),**extra,passa=passa if claro else 'sem referência'))
        for fam in FAM:
            a,b=[lote(pri,fam) for pri in PRI]
            if a is None or b is None:
                continue
            dif.append(dict(ns=ns,fam=fam,n=n,delta=(b.A-a.A).mean(),**ci('delta',media(b.A-a.A)),
                delta_cob=(b.cobre-a.cobre).mean(),**ci('delta_cob',media(b.cobre-a.cobre)),
                razao=b.largura.mean()/a.largura.mean(),**ci('razao',media(b.largura)/media(a.largura))))
    if faltam and not parcial:
        raise ValueError(f'Lotes incompletos {faltam}')
    return pd.DataFrame(rows),pd.DataFrame(dif)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pasta',type=Path,default=C8/'a100')
    p.add_argument('--parcial',action='store_true')
    args=p.parse_args()
    df=ler(args.pasta)
    nome='parcial_' if args.parcial else ''
    df.to_csv(OUT/(nome+'ceus.csv'),index=False)
    res,dif=resumo(df,args.parcial)
    res.to_csv(OUT/(nome+'criterios.csv'),index=False)
    dif.to_csv(OUT/(nome+'priors.csv'),index=False)
    print(df.fonte.value_counts())
    print(res[['ns','prior','fam','A','vies','cobertura','custo','bons_A','bons_p','passa']].round(5).to_string(index=False))
