"""Mocks com correlações harmônicas de quatro janelas e bin 1 preservado."""
import numpy as np
import healpy as hp
from scipy.ndimage import gaussian_filter1d
from src import mocks
from src.dados import LRG, carregar_tabela
from .dados import MOCKS, FAMILIAS


def espectros():
    import camb
    nz=np.genfromtxt(LRG/'redshift_dist/main_lrg_pz_dndz_iron_v0.4_dz_0.02.txt',names=True)
    z=.5*(nz['zmin']+nz['zmax'])
    p=camb.CAMBparams()
    plano=mocks.PLANCK18
    p.set_cosmology(**{k:v for k,v in plano.items() if k not in ('As','ns')})
    p.InitPower.set_params(As=plano['As'],ns=plano['ns'])
    p.Want_CMB=False
    p.set_for_lmax(767,lens_potential_accuracy=0,nonlinear=False)
    p.SourceWindows=[camb.sources.SplinedSourceWindow(z=z,
        W=gaussian_filter1d(nz[f'bin_{k}_combined'],1.),bias=2.,source_type='counts') for k in range(1,5)]
    for termo in ('redshift','velocity','timedelay','ISW','potential','lensing'):
        setattr(p.SourceTerms,'counts_'+termo,False)
    s=camb.get_results(p).get_source_cls_dict(lmax=767,raw_cl=True)
    cl=np.array([[s[f'W{i}xW{j}'] for j in range(1,5)] for i in range(1,5)]).transpose(2,0,1)
    with np.load(MOCKS/'geometria.npz') as f:
        g=[f['cl_gauss']]
        pix=[f['cl_pix']]
        win=f['janela']
    for i in range(1,4):
        pix.append(cl[:,i,i]*win**2)
        g.append(mocks.espectro_gaussiano(pix[-1])[0])
    # Conservar os autos gaussianos convertidos individualmente e as
    # correlações do CAMB no log. Os cruzados do contraste mudam com exp.
    scale=np.sqrt(cl[2:].diagonal(axis1=1,axis2=2))
    R=cl[2:]/scale[:,:,None]/scale[:,None,:]
    assert np.linalg.eigvalsh(R).min()>0
    L=np.zeros_like(cl)
    L[2:]=np.linalg.cholesky(R)*np.sqrt(np.array(g).T[2:])[:,:,None]
    return dict(cg=np.array(g),clpix=np.array(pix),L=L,cor=R)


def campos(h, L, i):
    # Primeiro ruído gaussiano idêntico ao de src.mocks.simular.
    seeds=[np.random.SeedSequence(i).spawn(1)[0],*np.random.SeedSequence([i,820]).spawn(3)]
    lmax=len(L)-1
    alms=[]
    res=[]
    for b,seed in enumerate(seeds):
        gen=np.random.default_rng(seed)
        size=hp.Alm.getsize(lmax)
        a=gen.standard_normal(size)+1j*gen.standard_normal(size)
        a[:lmax+1]=np.sqrt(2)*a[:lmax+1].real
        alms.append(a)
        alm=sum(hp.almxfl(alms[k],L[:,b,k]/np.sqrt(2)) for k in range(b+1))
        var=(2*np.arange(lmax+1)+1)@np.sum(L[:,b]**2,axis=1)/(4*np.pi)
        res.append(np.expm1(hp.alm2map(alm,256,pol=False)[h]-var/2))
    return np.array(res)


def parametros():
    t=carregar_tabela(1)
    counts=[t['n']]
    for b in (2,3,4):
        u=carregar_tabela(b)
        for k in ('hpix','fpix','s'):
            np.testing.assert_array_equal(t[k],u[k])
        counts.append(u['n'])
    counts=np.array(counts)
    rates=counts.sum(axis=1)/t['fpix'].sum()
    return t,counts,rates


def gerar(i,t,rates,L):
    f=t['fpix']
    gal=campos(t['hpix'],L,i)
    y=np.empty((4,len(f),3),'i4')
    with np.load(MOCKS/f'mock_{i:04d}.npz') as a:
        np.testing.assert_allclose(gal[0],a['delta'],atol=2.e-7,rtol=2.e-7)
        for k,nome in enumerate(FAMILIAS):
            y[0,:,k]=a['n_'+nome]
        F=a['F_nao_linear'].astype(float)
    G=t['s'][:,t['nomes'].index('estrelas')]
    G=G/np.average(G,weights=f)
    for k in range(1,4):
        rng=np.random.default_rng([i,k,843])
        base=rates[k]*f
        taxa=base*(1+gal[k])
        n=rng.poisson(taxa)
        y[k,:,0]=n
        y[k,:,1]=rng.binomial(n,np.minimum(1.,F))+rng.poisson(taxa*np.maximum(F-1,0))
        p=.03*rates[0]/rates[k]
        y[k,:,2]=rng.binomial(n,1-p)+rng.poisson(base*p*G)
    return gal,y
