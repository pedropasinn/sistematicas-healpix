"""Termo de composição em pseudo-Cℓ. O espectro fiducial é o dos mocks C1."""
import numpy as np
import healpy as hp
from scipy.special import roots_legendre
from numpy.polynomial.legendre import legvander
from src import populacao as P
from src.seeing import ROOT, OUT, V
from src.seeing.injecao import amostra


def distribuicoes(t):
    """Retorna histogramas nos quintis e réplicas removendo um pai por vez."""
    c,sel,j,fraca,_ = amostra(t)
    c = {k:v[sel] for k,v in c.items()}
    m = t["m"]
    f = t["fpix"][m]
    pai = np.unique(t["pai"][m],return_inverse=True)[1]
    q,_ = P.quintis(t["visitas"][:,1],f)
    area = np.bincount(q,f)/f.sum()
    with np.load(ROOT/"saidas/c3/F_b8.npz") as arq:
        np.testing.assert_array_equal(arq["hpix"],t["hpix"][m])
        w = 1/arq["boost_46"][j]
    nz = np.genfromtxt(P.NZ,names=True)
    z = (nz["zmin"]+nz["zmax"])/2
    g = (pai[j]*5+q[j])*2+fraca
    saida = {}
    for k,sigma in [("principal",True),("foto",False)]:
        cel,cond,_,_ = P.calibrar(c,z,nz["bin_1_south"],sigma)
        u = len(cond)
        v = np.bincount(g*u+cel,weights=w,minlength=(pai.max()+1)*10*u).reshape(-1,5,2,u)
        h = np.concatenate((v.sum(0,keepdims=True),P.excluir(v)),axis=0)
        h = h@cond
        cont = h.sum(-1)
        frac = cont[:,:,1]/cont.sum(-1)
        pop = h.sum(1)/cont.sum(1)[:,:,None]
        total = h.sum(2)/cont.sum(-1)[:,:,None]
        media = np.einsum('q,bqz->bz',area,total)
        # A média de área é a referência homogênea nos dois contrastes.
        mix = media[:,None,:]+(frac-(frac@area)[:,None])[:,:,None]*(pop[:,1]-pop[:,0])[:,None,:]
        for nome,a in [("fracao",mix),("completo",total)]:
            np.testing.assert_allclose(a.sum(-1),1)
            assert a.min()>-1e-12
            saida[k+"_"+nome] = a
    return z,q,area,frac,saida


def mascaras(t,q,lmax=767,lout=200):
    """Matrizes de acoplamento por par de quintis. A soma equivale à máscara Sul."""
    m = t["m"]
    f = t["fpix"][m]
    h = t["hpix"][m]
    alms = []
    for i in range(5):
        mapa = np.zeros(hp.nside2npix(256))
        mapa[h] = f*(q==i)
        alms.append(hp.map2alm(mapa,lmax=lmax,iter=3,pol=False))
    pares = np.array(np.triu_indices(5)).T
    ell = np.arange(lmax+1)
    x,w = roots_legendre((2*lmax+lout)//2+2)
    L = legvander(x,lmax)
    H = L[:,:lout+1].T*(2*np.pi*w)
    B = L*((2*ell+1)/(4*np.pi))
    blocos = []
    norm = f@f/hp.nside2npix(256)
    for a,b in pares:
        # Soma dos pares ordenados e normalização por <máscara²>.
        cl = hp.alm2cl(alms[a],alms[b])
        blocos.append((H*(B@cl))@B*((1 if a==b else 2)/norm))
    return pares,np.array(blocos)


def png(z,lmax):
    """d ln Cℓ/df_NL local, na convenção de src.mocks.teoria para b=2."""
    import camb
    from src.mocks import PLANCK18
    p = camb.CAMBparams()
    p.set_cosmology(**{k:v for k,v in PLANCK18.items() if k not in ("As","ns")})
    p.InitPower.set_params(As=PLANCK18["As"],ns=PLANCK18["ns"])
    p.WantCls = p.Want_CMB = p.DoLensing = False
    p.set_matter_power(redshifts=[z,0.], kmax=2.)
    r = camb.get_results(p)
    k = (np.arange(lmax+1)+.5)/r.comoving_radial_distance(z)
    tr = r.get_matter_transfer_data()
    t = tr.transfer_z('delta_tot',0)
    tk = np.interp(k,tr.q,t/t[0])
    d,d0 = r.get_sigma8()
    return 3*1.686*p.omegam*(p.H0/299792.458)**2/(k*k*tk*d/d0)


def espectros(h,area,kernel,pares):
    """ΔCℓ^{ij}/Cℓ fiducial. Conserva os cruzados e as margens nas réplicas."""
    ref = np.einsum("q,bqz->bz",area,h)
    i,j = pares.T
    den = (ref*ref)@kernel.T
    return ((h[:,i]*h[:,j])@kernel.T)/den[:,None,:]-1


def fisher(ell,base,resp,delta,ruido,fs,lo,hi):
    """Fisher diagonal aproximado. A e f livres, mais A com f fixo."""
    ok = (ell>=lo)&(ell<=hi)
    X = np.column_stack([base,resp])[ok]
    inv = fs*(2*ell[ok]+1)/2/(base[ok]+ruido)**2
    G = (X.T*inv)@X
    cov = np.linalg.inv(G)
    b = delta[:,ok]@(inv[:,None]*X)
    proj = b@cov
    return np.c_[b[:,0]/G[0,0],proj],np.r_[1/np.sqrt(G[0,0]),np.sqrt(np.diag(cov))]


def marginalizar(media,cov,termo,cov_termo,escala=1.,sigma=0.):
    """Soma template de amplitude gaussiana e erro de forma independente.

    Exato para t = (escala + epsilon) * termo + erro_forma, com epsilon
    de desvio sigma. A entrada cov deve excluir a incerteza da calibração.
    """
    return media+escala*termo,cov+cov_termo+sigma**2*np.outer(termo,termo)
