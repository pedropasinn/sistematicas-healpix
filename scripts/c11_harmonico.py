"""Prior harmônico nativo. Piloto CPU com Healpy, sem expansão local da precisão."""
from pathlib import Path
import argparse
import time
import numpy as np
from scipy.linalg import cholesky,solve_triangular
from c11_orbita import atualizar

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'saidas/c11'
FAM=('limpo','nao_linear','aditiva')


def dados(f,ref=False):
    e,g=f['e'],f['g']
    X=np.c_[np.ones(len(g)),f['x'],g-1]
    pr=np.r_[0.,1/np.r_[np.full(11,.12),.08,.08,.05,.08]**2]
    star=np.eye(len(pr))[0]+np.eye(len(pr))[-1]
    if ref:
        X,pr,star=X[:,:1],pr[:1],star[:1]
    B=solve_triangular(cholesky((X.T*e)@X+np.diag(pr)),np.eye(len(pr)))
    return X@B,B,pr[:,None],star[:,None],e[:,None],g[:,None],f['v'][:,None]/2


def piloto(i,passo,L,retidos,aquecer,fam,ref,seed,teste):
    import healpy as hp
    f=np.load(ROOT/'saidas/c8/entrada/ns256.npz')
    H=f['hpix']
    X,B,pr,star,e,g,v=dados(f,ref)
    n=f['n'][:,i,FAM.index(fam),None].astype(float)
    cl=np.load(ROOT/'saidas/mocks/bin1/geometria.npz')['cl_gauss']
    ns=256
    omega=4*np.pi/hp.nside2npix(ns)
    ell,m=hp.Alm.getlm(len(cl)-1)
    scale=np.sqrt(cl[ell]/(1.+(m>0)))
    freq=1/np.sqrt(1+cl[ell]*e.mean()/omega)
    def synth(u):
        return hp.alm2map(u*scale,ns,pol=False)[H,None]
    def adj(t):
        full=np.zeros(hp.nside2npix(ns))
        full[H]=t[:,0]/omega
        return hp.map2alm(full,lmax=len(cl)-1,iter=0,pol=False)*(scale*(1+(m>0)))
    rng=np.random.default_rng([seed,i,FAM.index(fam)])
    def noise():
        u=rng.normal(size=len(m))+1j*rng.normal(size=len(m))
        u[:len(cl)]=u[:len(cl)].real
        return u
    u=noise()
    t=rng.normal(size=n.shape)
    np.testing.assert_allclose((synth(u)*t).sum(),np.vdot(u,adj(t)).real,rtol=1e-10)
    d=np.zeros((len(pr),1))
    p=np.zeros(1)
    a=np.ones(1)
    def energia(u,d,a,p):
        s=np.sqrt(a)
        z=s*(synth(u)+X@d)-g*p
        b=B@d-star*(p/s)
        gal=np.exp(z-a*v)
        t=gal+p*g
        r=s*gal*(e-n/t)
        E=.5*(np.vdot(u,u).real+(b*b*pr).sum())+(e*t-n*np.log(t)).sum()
        return E,u+adj(r),X.T@r+B.T@(pr*b),z
    def norma(w,r):
        return np.vdot(w,w).real+np.sum(r**2)
    def mover(u,d,a,p,h):
        w,r=noise(),rng.normal(size=d.shape)
        E,gu,gd,z=energia(u,d,a,p)
        E+=.5*norma(w,r)
        y,b=u,d
        for j in range(L):
            lam=.1931833275037836
            for kick,drift in [(lam,.5),(1-2*lam,.5)]:
                w,r=w-h*kick*freq*gu,r-h*kick*gd
                y,b=y+h*drift*freq*w,b+h*drift*r
                Ep,gu,gd,zz=energia(y,b,a,p)
            w,r=w-h*lam*freq*gu,r-h*lam*gd
        ratio=E-Ep-.5*norma(w,r)
        if np.log(rng.random())<ratio:
            return y,b,zz,ratio,True
        return u,d,z,ratio,False

    path=OUT/f"harm_{fam}_{i}_{int(ref)}_{seed}{'_teste' if teste else ''}.csv"
    ck=path.with_suffix('.npz')
    start=-aquecer
    if ck.exists():
        import json
        with np.load(ck) as ar:
            assert list(ar['cfg'])==[passo,L,aquecer]
            u,d,a,p,start=[ar[k] for k in ('u','d','a','p','start')]
            rng.bit_generator.state=json.loads(str(ar['rng']))
        path.write_text('\n'.join(path.read_text().splitlines()[:1+int(start)+aquecer])+'\n')
    with open(path,'a' if ck.exists() else 'w') as fp:
        if not ck.exists():
            print('i,A,p,a,aceite,logMH,escala,h,segundos,intercepto',file=fp)
        for j in range(int(start),retidos):
            ini=time.monotonic()
            h=passo*rng.uniform(.89,1.11)
            if teste and j>=0:
                h=[.42,.51,.60,.68,.76,.84][j%6]
            if j<10-aquecer:
                h*=.6
            u,d,z,lr,ok=mover(u,d,a,p,h)
            ac=False
            if j>=-aquecer*3//4 and not teste:
                pg=np.sqrt(a)*((star*pr).T@(B@d-star*p/np.sqrt(a)))[0]
                gg=(pr*star**2).sum()
                # Em referência, um MH unidimensional simétrico em log s.
                if ref:
                    l=rng.normal(0,.003)
                    aa=a*np.exp(2*l)
                    la=l+np.sum(n*(np.expm1(l)*z-(aa-a)*v)-e*(np.exp(np.exp(l)*z-aa*v)-np.exp(z-a*v)))
                    ac=bool(np.log(rng.random())<la and .25<aa[0]<4)
                    if ac: a=aa
                else:
                    _,a,p,acc=atualizar(z,a,p,e,g,v,n,pg,gg,0.,.01,'misto',rng.random((3,1)),rng.normal(size=1))
                    ac=acc[0]
            inter=(np.sqrt(a)*(B@d)[0]-p)[0]
            assert np.isfinite(lr) and abs(inter)<.9
            A=np.expm1(2*v[0,0]*a[0])/np.expm1(2*v[0,0])
            print(j,A,p[0],a[0],int(ok),lr,int(ac),h,time.monotonic()-ini,inter,sep=',',file=fp,flush=True)
            if (j+1)%25==0 or j+1==retidos:
                import json
                tmp=ck.with_suffix('.tmp.npz')
                np.savez(tmp,u=u,d=d,a=a,p=p,start=j+1,rng=json.dumps(rng.bit_generator.state),cfg=[passo,L,aquecer])
                tmp.replace(ck)
                print(path.name,j,A,p,lr,flush=True)


if __name__=='__main__':
    par=argparse.ArgumentParser(description=__doc__)
    for k,val in dict(i=0,passo=.58,L=3,retidos=500,aquecer=100,seed=112).items():
        par.add_argument('--'+k,default=val,type=type(val))
    par.add_argument('--fam',choices=FAM,default='limpo')
    par.add_argument('--ref',action='store_true')
    par.add_argument('--teste',action='store_true')
    piloto(**vars(par.parse_args()))
