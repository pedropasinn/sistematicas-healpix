"""Limite adversarial para a contribuição de intrusos ao excesso no pixel nativo."""
from pathlib import Path
import numpy as np
import pandas as pd
import healpy as hp

root=Path(__file__).resolve().parents[1]
out=root/'saidas/c11'
c8=root/'saidas/c8'


def main():
    f=np.load(c8/'entrada/ns256.npz')
    n,h,e,g=f['real'].astype(float),f['hpix'],f['e'],f['g']
    maps=np.load(c8/'cache/mapas.npz')
    ids=np.load(c8/'cache/alvos1.npz')
    rot=np.load(c8/'cache/rotulos1.npz')
    np.testing.assert_array_equal(ids['id'][rot['linhas']],rot['TARGETID'])
    st=(rot['COADD_FIBERSTATUS']==0)&(rot['ZWARN']==0)&(np.char.strip(rot['SPECTYPE'].astype('U8'))=='STAR')
    lookup=np.full(hp.nside2npix(256),-1)
    lookup[h]=np.arange(len(h))
    pix=lookup[maps['hpix']][ids['pix']]
    np.testing.assert_array_equal(n,np.bincount(pix,minlength=len(n)))
    estrelas=np.bincount(pix[rot['linhas'][st]],minlength=len(n))
    x=np.c_[np.ones(len(e)),f['x'],g]
    X=x@np.linalg.pinv((x.T*e)@x)
    def residuo(v):
        return v-e*(X@(x.T@v))
    r=residuo(n)
    p=pd.read_csv(c8/'pureza.csv').iloc[0]
    nest=hp.ring2nest(256,h)
    rows=[]
    for ns in (256,128,64):
        i=nest//(256//ns)**2
        b=np.bincount(i,r)
        Q=b@b-n.sum()
        ref=pd.read_csv(out/'pares_mocks.csv')[f'auto{ns}'].mean()
        w=b[i]
        grad=2*(w-x@(X.T@(e*w)))-1
        # Q(n-d)=Q(n)-grad.d+||agregar(R d)||² >= Q(n)-grad.d.
        gains=np.sort(np.repeat(grad,n.astype(int)))[::-1]
        reducao=np.maximum(gains,0.).cumsum()
        precisa=np.searchsorted(reducao,Q-ref)+1
        rem=n-estrelas
        clean=np.bincount(i,residuo(rem))
        for k in (0,1,3):
            m=int(np.ceil((p.p+k*p.sd)*n.sum()))
            rows.append(dict(ns=ns,sigmas=k,m=m,A=Q/ref,min_A=(Q-reducao[m-1])/ref,
                       minimo_excluir=precisa,fracao_min=precisa/n.sum(),n_star=estrelas.sum(),
                       sem_star=(clean@clean-rem.sum())/ref*(n.sum()/rem.sum())**2))
    df=pd.DataFrame(rows)
    df.to_csv(out/'limites.csv',index=False)
    print(df.to_string(index=False))


if __name__=='__main__':
    main()
