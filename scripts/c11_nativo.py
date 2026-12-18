"""Teste da recorrência até m=767 sem alocar todas as matrizes na RAM local."""
from pathlib import Path
import healpy as hp
import numpy as np
from c11_sht import legendre

out=Path(__file__).resolve().parents[1]/'saidas/c11'


def validar():
    f=np.load(out/'entrada/nativo.npz')
    cl=f['cl']
    L=len(cl)
    rng=np.random.default_rng(179)
    ell,m=hp.Alm.getlm(L-1)
    alm=rng.normal(size=len(m))+1j*rng.normal(size=len(m))
    alm[:L]=alm[:L].real
    u=np.zeros((L,L),complex)
    u[m,ell]=alm
    ref=hp.alm2map(alm*np.sqrt(cl[ell]/(1.+(m>0))),256,pol=False)[f['hpix']]
    wave=np.zeros((len(f['size']),L),complex)
    for a,mat in enumerate(legendre(f['z'],cl,partes=24)):
        k=mat.shape[0]
        lo=a*k
        q=u[lo:lo+k,lo:]
        parity=1-2*((np.arange(k)[:,None]+np.arange(q.shape[1]))%2)
        wave[:512,lo:lo+k]=np.einsum('mrl,ml->rm',mat,q)
        wave[512:,lo:lo+k]=np.einsum('mrl,ml->rm',mat[:,-2::-1],q*parity)
        del mat
    n=f['size'][:,None]
    m=np.arange(L)
    chi=np.arange(2048)
    chi=np.where(chi<1024,chi,chi-2048)
    left=np.exp((1j*np.pi/n)*(m*m+f['shift'][:,None]*m))
    fft=np.fft.fft(np.exp((-1j*np.pi/n)*chi**2),axis=1)
    ring,pos=f['ring'],f['pos']
    right=np.exp(1j*np.pi*pos.astype(float)**2/n[ring,0])
    pred=(np.fft.ifft(np.fft.fft(wave*left,n=2048)*fft)[ring,pos]*right).real
    print('Erro máximo e RMS nativo',abs(pred-ref).max(),np.sqrt(((pred-ref)**2).mean()),flush=True)
    np.testing.assert_allclose(pred,ref,atol=1.e-9)


if __name__=='__main__':
    validar()
