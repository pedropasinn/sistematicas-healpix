"""Fração estelar por pós-estratificação, com jackknife espacial completo."""
from c8_ambiente import OUT,CACHE
import healpy as hp
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def estimar(cel,b,ok,y,mascara=None):
    """Empresta 10 observações da média regional combinada por estrato.

    A divisão da célula em três regiões é a dimensão mais lenta. Agrega
    regiões dentro da mesma célula se o suporte espectroscópico for baixo.
    """
    if mascara is not None:
        cel,b,ok,y=(a[mascara] for a in (cel,b,ok,y))
    ncel=96
    nc=3*ncel
    bloc,idx=np.unique(b,return_inverse=True)
    def acum(j):
        h=np.bincount(idx[j]*nc+cel[j],minlength=len(bloc)*nc).reshape(-1,3,ncel)
        total=h.sum(0,keepdims=True)
        return np.concatenate([total,total-h])
    nt=acum(slice(None))
    n=acum(ok)
    st=acum(ok&y)
    # Se nem sequer o agrupamento inter-regional contém espectros, usar
    # a taxa global daquela exclusão e registrar o tamanho do extrapolado.
    tp=n.sum(1,keepdims=True)
    sp=st.sum(1,keepdims=True)
    global_=sp.sum(2,keepdims=True)/tp.sum(2,keepdims=True)
    pai=np.divide(sp,tp,out=np.broadcast_to(global_,tp.shape).copy(),where=tp>0)
    taxa=(st+10*pai)/(n+10)
    fr=(nt*taxa).sum((1,2))/nt.sum((1,2))
    return dict(p=fr[0],ep=fr[1:].std()*np.sqrt(len(bloc)-1),blocos=len(bloc),
                bruto=st[0].sum()/n[0].sum(),alvos=nt[0].sum(),nspec=n[0].sum(),
                nstar=st[0].sum(),sem_suporte=nt[0][n[0]==0].sum()/nt[0].sum(),
                sem_pai=(nt[0]*(tp[0]==0)).sum()/nt[0].sum())


def modelo_forma(mapa,pix,cel,ok,y):
    """Forma de sensibilidade. Poisson raro com exposição de alvos por pixel."""
    # Pesos de desenho com limite. Os níveis são calibrados separadamente.
    n=np.bincount(cel,minlength=288)
    ns=np.bincount(cel[ok],minlength=288)
    pesos=np.minimum(30.,n/np.maximum(ns,1))[cel[ok]]
    w=mapa['fpix']
    def pad(v):
        z=v.astype(float)-np.average(v,weights=w)
        return np.clip(z/np.sqrt(np.average(z*z,weights=w)),-4,4)
    x=np.column_stack([np.ones(len(w)),np.log(np.maximum(1.,mapa['estrelas'])),
                       pad(mapa['EBV']),pad(mapa['GALDEPTH_Z'])])
    x[:,1]-=np.average(x[:,1],weights=w)
    exp=np.bincount(pix[ok],pesos,minlength=len(w))
    resp=np.bincount(pix[ok],pesos*y[ok],minlength=len(w))
    def fun(b):
        z=x@b
        pred=exp*np.exp(z)
        return (pred-resp*z).sum()/resp.sum(),(x.T@(pred-resp))/resp.sum()
    fit=minimize(fun,[np.log(resp.sum()/exp.sum()),1.,0.,0.],jac=True,method='BFGS')
    if np.linalg.norm(fit.jac)>1.e-4:
        raise RuntimeError(fit.message)
    g=np.exp(x@fit.x)
    return g/np.average(g,weights=w),fit.x[1:]


def analisar(k,mp,qs):
    with np.load(CACHE/f'alvos{k}.npz') as f:
        pix=f['pix']
        # tipo PSF é covariável fotométrica, nunca rótulo estelar.
        obj=4*f['psf'].astype('i4')+2*(f['fluxo']>=np.median(f['fluxo'])).astype('i4')+(
          f['photo']>=np.median(f['photo']))
        ids=f['id']
    reg=mp['reg'][pix].astype('i4')
    b=hp.ring2nest(256,mp['hpix'])[pix]//1024
    terc=np.searchsorted(np.quantile(mp['estrelas'],[1/3,2/3]),mp['estrelas'])
    env=4*terc+2*(mp['EBV']>np.median(mp['EBV'])).astype('i4')+(mp['GALDEPTH_Z']>np.median(mp['GALDEPTH_Z']))
    cel=96*reg+8*env[pix]+obj
    with np.load(CACHE/f'rotulos{k}.npz') as f:
        ix=f['linhas']
        np.testing.assert_array_equal(ids[ix],f['TARGETID'])
        def marca(mask):
            out=np.zeros(len(pix),bool)
            out[ix]=mask
            return out
        estrela=marca(np.char.strip(f['SPECTYPE'].astype('U8'))=='STAR')
        baixo=marca(abs(f['Z'])<.003)
        obs=marca(f['COADD_FIBERSTATUS']==0)
        ok=obs&marca(f['ZWARN']==0)
        alta=ok&marca((f['DELTACHI2']>15)&(f['TSNR2_LRG']>40))
        primaria=ok&marca(f['ZCAT_PRIMARY'].astype(bool))
    r=estimar(cel,b,ok,estrela)
    completo=r['p']
    alt={}
    for label,c,sel,y in [('so_mapa',cel-obj,ok,estrela),('zbaixo',cel,ok,baixo),
                          ('uniao',cel,ok,baixo|estrela),('sem_zwarn',cel,obs,estrela),
                          ('alta',cel,alta,estrela),('primaria',cel,primaria,estrela)]:
        alt[label]=estimar(c,b,sel,y)['p']
    sis=max(abs(v-completo) for v in alt.values())
    sem=np.bincount(b[ok],minlength=768)==0
    r.update(bin=k,pareados=len(ix),fibra_ok=obs.sum(),blocos_ok=(~sem).sum(),
             alvos_sem_bloco=sem[b].mean(),**alt,sis=sis,
             sd=np.sqrt(r['ep']**2+sis**2+.0005**2))
    # Extremos sob identificação parcial do efeito da remoção de ZWARN.
    r.update(lim_inf=(ok&estrela).sum()/obs.sum(),lim_sup=((ok&estrela).sum()+(obs&~ok).sum())/obs.sum())
    grupos=[]
    for label,q in qs.items():
        for i in np.unique(q):
            mask=q[pix]==i
            a=estimar(cel,b,ok,estrela,mask)
            a.update(bin=k,mapa=label,q=int(i+1),minimo=mp[label][q==i].min(),
                     maximo=mp[label][q==i].max(),media=mp[label][pix[mask]].mean())
            grupos.append(a)
    g,coef=modelo_forma(mp,pix,cel,ok,estrela)
    r.update(log_estrelas=coef[0],ebv=coef[1],prof=coef[2])
    return r,grupos,g


def executar():
    with np.load(CACHE/'mapas.npz') as z:
        mp=dict(z)
    qs={'reg':mp['reg']}
    for k in ['estrelas','EBV','GALDEPTH_Z']:
        x=mp[k]
        j=np.argsort(x)
        w=np.cumsum(mp['fpix'][j])
        qs[k]=np.searchsorted(x[j[np.searchsorted(w,w[-1]*np.arange(1,5)/5)]],x,side='right')
    res,grupos,formas=[],[],[]
    for k in range(1,5):
        r,a,g=analisar(k,mp,qs)
        res.append(r)
        grupos.extend(a)
        formas.append(g)
        print(r,flush=True)
    pd.DataFrame(res).to_csv(OUT/'pureza.csv',index=False)
    pd.DataFrame(grupos).to_csv(OUT/'tendencias.csv',index=False)
    np.savez(OUT/'formas.npz',hpix=mp['hpix'],g=formas)


if __name__=='__main__':
    executar()
