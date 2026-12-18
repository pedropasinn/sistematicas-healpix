"""Síntese escalar de alm brancos. Simetria norte/sul e Bluestein em anéis HEALPix."""
import numpy as np
import jax
import jax.numpy as j
jax.config.update('jax_enable_x64',True)


def aneis(ns,hpix):
    import healpy as hp
    start,n,z,_,shift=hp.ringinfo(ns,np.arange(1,4*ns))
    ring=np.searchsorted(start,hpix,side='right')-1
    pos=hpix-start[ring]
    return dict(z=z[:2*ns],size=n,shift=shift,ring=ring.astype('i4'),pos=pos.astype('i4'))


def legendre(z,cl,partes=8):
    """Y_lm(theta,0) sqrt(C_l*(2-delta_m0)). Recorrência em precisão estendida."""
    L=len(cl)
    assert L%partes==0
    z=z.astype(np.longdouble)
    sen=np.sqrt(1-z*z)
    mm=np.full_like(z,1/np.sqrt(4*np.pi))
    for start in range(0,L,L//partes):
        stop=start+L//partes
        m=np.arange(start,stop)[:,None]
        nao=np.zeros((len(m),len(z)),np.longdouble)
        atual=nao.copy()
        for i in range(start,stop):
            if i:
                mm*=-sen*np.sqrt((2*i+1)/(2*i))
            atual[i-start]=mm
        bloco=np.zeros((len(m),len(z),L-start))
        a0=np.ones_like(m,dtype=float)
        for l in range(start,L):
            k=min(l+1-start,len(m))
            bloco[:k,:,l-start]=atual[:k]*np.sqrt(cl[l]*(1.+(m[:k]>0)))
            a=np.sqrt(((2*l+1)*(2*l+3))/((l+1)**2-m[:k]**2))
            prox=a*(z*atual[:k]-nao[:k]/a0[:k])
            nao[:k],atual[:k]=atual[:k].copy(),prox
            a0[:k]=a
        yield bloco


def preparar(f):
    n=f['size'][:,None]
    L=len(f['cl'])
    width=2*len(f['z'])
    m=np.arange(L)
    chi=np.arange(2*width)
    chi=np.where(chi<width,chi,chi-2*width)
    left=np.exp((1j*np.pi/n)*(m*m+f['shift'][:,None]*m))
    fft=np.fft.fft(np.exp((-1j*np.pi/n)*chi**2),axis=1)
    ring,pos=f['ring'],f['pos']
    right=np.exp(1j*np.pi*pos.astype(float)**2/n[ring,0])
    # O volume de dados na CPU fica limitado a um bloco de Legendre por vez.
    mat=tuple(jax.device_put(a).block_until_ready() for a in legendre(f['z'],f['cl']))
    return mat,*jax.device_put((left,fft,ring,pos,right))


def sintese(u,fix):
    """u[m,l,real_imag,cadeia]. A transposta é o VJP linear da síntese inteira."""
    mat,left,fft,ring,pos,right=fix
    parts=[]
    for a,b in enumerate(mat):
        k=b.shape[0]
        q=u[a*k:(a+1)*k,a*k:]
        signs=1-2*((j.arange(k)[:,None]+j.arange(q.shape[1]))%2)
        both=j.stack([q,q*signs[:,:,None,None]],axis=2)
        parts.append(j.einsum('mrl,mlsci->mrsci',b,both))
    vals=j.concatenate(parts,axis=0)
    ns=j.concatenate([vals[:,:,0],vals[:,-2::-1,1]],axis=1)
    data=jax.lax.complex(ns[:,:,0],ns[:,:,1]).transpose(2,1,0)*left
    spec=j.fft.fft(data,n=fft.shape[-1],axis=-1)
    wave=j.fft.ifft(spec*fft,axis=-1)
    return (wave[:,ring,pos]*right).real.T


def frequencia(cl,e,ns):
    m=j.arange(len(cl))[:,None,None,None]
    l=j.arange(len(cl))[None,:,None,None]
    ativos=(m<=l)&((m!=0)|(j.arange(2)[None,None,:,None]==0))
    return ativos*jax.lax.rsqrt(1+j.asarray(cl)[None,:,None,None]*float(e.mean())*(12*ns**2/(4*np.pi)))


def teste(ns):
    import healpy as hp
    rng=np.random.default_rng(111)
    L=3*ns
    h=rng.permutation(hp.nside2npix(ns))
    cl=(np.arange(L)+1.)**-2
    fix=preparar(dict(**aneis(ns,h),cl=cl))
    u=rng.normal(size=(L,L,2,2))
    r=rng.normal(size=(len(h),2))
    msk=np.asarray(frequencia(cl,np.array([0.]),ns))
    u*=msk
    def par(y,x,d):
        fun=lambda t:sintese(t,d)
        return fun(y),jax.linear_transpose(fun,y)(x)[0]
    syn,adj=map(np.asarray,jax.jit(par)(u,r,fix))
    ell,m=hp.Alm.getlm(L-1)
    for i in range(2):
        alm=(u[m,ell,0,i]+1j*u[m,ell,1,i])*np.sqrt(cl[ell]/(1+(m>0)))
        y=hp.alm2map(alm,ns,pol=False)[h]
        x=np.zeros(len(y))
        x[h]=r[:,i]
        at=hp.map2alm(x,iter=0,pol=False)*len(y)/(4*np.pi)*np.sqrt(cl[ell]*(1+(m>0)))
        got=adj[m,ell,0,i]+1j*adj[m,ell,1,i]
        print(ns,i,'erro max. sintese e adjunto',abs(y-syn[:,i]).max(),abs(at-got).max(),flush=True)
        np.testing.assert_allclose(syn[:,i],y,atol=1.e-9)
        np.testing.assert_allclose(got,at,atol=1.e-8)


if __name__=='__main__':
    import sys
    teste(int(sys.argv[1]) if len(sys.argv)>1 else 32)
