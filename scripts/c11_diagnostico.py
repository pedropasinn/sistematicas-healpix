"""Diagnósticos por parâmetro para cadeias C8 e C11. Apenas NumPy e SciPy."""
import io
import csv
import json
import zipfile
from pathlib import Path
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from scipy.fft import rfft,irfft,next_fast_len


def ess(x):
    """ESS multichain em cadeias divididas. Pares positivos monótonos de Geyer."""
    m,n=x.shape
    if np.ptp(x)==0:
        return np.nan
    if np.all(np.ptp(x,axis=1)==0):
        return 0.
    z=x-x.mean(1,keepdims=True)
    k=next_fast_len(2*n)
    ac=irfft(np.abs(rfft(z,n=k))**2,n=k)[:,:n].mean(0)/n
    W=ac[0]*n/(n-1)
    if W<=0:
        return 0.
    var=ac[0]+x.mean(1).var(ddof=1)
    rho=1-(W-ac)/var
    rho[0]=1.
    pairs=rho[:n//2*2].reshape(-1,2).sum(1)
    tau=-1+2*np.maximum(np.minimum.accumulate(pairs),0.).sum()
    return m*n/max(tau,1/np.log10(m*n))


def diagnostico(v):
    """v[tempo,cadeia]. Constante global é indeterminada, não é convergência."""
    s=len(v)//2
    if s<4 or not np.isfinite(v).all():
        raise ValueError('Traço curto ou não finito')
    x=v[:2*s].reshape(2,s,-1).transpose(0,2,1).reshape(-1,s)
    def rank(z):
        return ndtri((rankdata(z)-.375)/(z.size+.25)).reshape(z.shape)
    def rh(z):
        w=z.var(axis=1,ddof=1).mean()
        if w==0 or np.all(np.ptp(z,axis=1)==0):
            return np.inf if np.ptp(z)>0 else np.nan
        return np.sqrt(1-1/s+z.mean(axis=1).var(ddof=1)/w)
    z=rank(x)
    r=np.fmax(rh(z),rh(rank(np.abs(x-np.median(x)))))
    lo,hi=np.quantile(x,[.05,.95])
    tail=np.minimum(ess((x<=lo).astype(float)),ess((x>=hi).astype(float)))
    return r,ess(z),tail


def arquivos(pasta):
    for arq in sorted(pasta.rglob('*.npz')):
        if arq.name.endswith(('.estado.npz','.parcial.npz')):
            continue
        with np.load(arq) as f:
            if 'config' in f and 'tr' in f:
                yield arq,f
    for arq in sorted(pasta.rglob('*.zip')):
        with zipfile.ZipFile(arq) as z:
            for name in sorted(z.namelist()):
                if name.endswith('.npz') and not name.endswith(('.estado.npz','.parcial.npz')):
                    with np.load(io.BytesIO(z.read(name))) as f:
                        if 'config' in f and 'tr' in f:
                            yield name,f


def resumir(f):
    c=json.loads(str(f['config']))
    t=f['tr']
    assert t.shape[:2]==(c['retidos'],c['cadeias']) and np.isfinite(t).all()
    row={k:c[k] for k in ('ns','i','fam','prior','modelo','seed','cadeias','retidos','aquecimento','sha')}
    row['metodo']=c.get('metodo','c8')
    dur=f['tempos'][c['aquecimento']//c['bloco']:].sum() if 'tempos' in f else np.nan
    row['segundos']=dur
    cols={str(k):t[:,:,i] for i,k in enumerate(f['colunas'])}
    A,p=cols['A'],cols['p']
    lo,hi=np.quantile(A,[.16,.84])
    row.update(A=A.mean(),lo=lo,hi=hi,largura=(hi-lo)/2,cobre=int(lo<=1<=hi),p=p.mean(),
               p_zero=np.mean(p==0),sd_p=p.std(),aceite=cols['aceita_campo'].mean(),
               pior_aceite=cols['aceita_campo'].mean(0).min(),max_H=np.max(abs(cols['erro_H'])),
               corr=np.corrcoef(A.ravel(),p.ravel())[0,1] if np.ptp(p)>0 else np.nan)
    cols['efetiva']=A*(1-p)**2
    for key in ['A','p','a','efetiva']+[k for k in cols if k.startswith(('beta','pot_'))]:
        r,b,t=diagnostico(cols[key])
        row.update({f'rh_{key}':r,f'bulk_{key}':b,f'tail_{key}':t,f'por_s_{key}':b/dur})
    return row


def gravar(path,rows):
    if not rows:
        raise ValueError('Nenhuma cadeia completa')
    tmp=path.with_suffix('.parcial.csv')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


if __name__=='__main__':
    import argparse
    par=argparse.ArgumentParser(description=__doc__)
    par.add_argument('pasta',type=Path)
    par.add_argument('csv',type=Path)
    args=par.parse_args()
    rows=[resumir(f) for _,f in arquivos(args.pasta)]
    gravar(args.csv,rows)
    print(len(rows),'céus. R-hat A < 1,01 em',sum(r['rh_A']<1.01 for r in rows))
