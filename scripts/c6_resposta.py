"""Traço do viés de score de A e do f_NL de multipolos 2–30, depois de projetar 18."""
import numpy as np
import pandas as pd
import healpy as hp
from scipy.special import j1
from scipy.spatial import cKDTree
from numpy.polynomial.legendre import legvander
from src.seeing import OUT, ler
from src.seeing.amplitude import C, geometria
from src.seeing.espectro import P, espectros


def scores(u,r,cl,deriv):
    with np.load(OUT/"cache/sul.npz") as data:
        d,w,z = data["d"],data["w"],data["z"]
        np.testing.assert_array_equal(data["h"],r["hpix"])
    inv = 1/(1+d)
    v = inv[:,None]*z
    # J W com J a precisão marginal no sistema diagonalizado.
    jw = inv[:,None]*w-v@np.linalg.solve(z.T@v,v.T@w)
    ha = (jw.T*d)@jw*.5
    Pmat = w.T@jw
    del w,jw
    curto = (cl*deriv)[:31]
    T = C.sinal(u,r,curto)
    hf = (Pmat@T)@Pmat*.5
    # F_AA analítico e demais entradas por traço direto.
    U = (v@np.linalg.inv(z.T@v))*np.sqrt(d)[:,None]
    V = v*np.sqrt(d)[:,None]
    D = inv*d
    aa = .5*((D@D)-2*np.sum((D[:,None]*U)*V)+np.trace((V.T@U)@(V.T@U)))
    af = np.sum(ha*T)
    F = np.array([[aa,af],[af,np.sum(hf*T)]])
    return np.array([ha,hf]),F


def histograma(u,r,q,pares,H,lmax):
    """Interpola em ângulo longe e em 1−cosθ perto. Mesma geometria de C2."""
    n = len(r["hpix"])
    inv = r["inv"]
    f = u["fpix"]
    w = f/np.bincount(inv,f)[inv]
    frac = np.bincount(5*inv+q,w,minlength=n*5).reshape(n,5)
    xyz = np.column_stack(hp.pix2vec(256,u["hpix"]))
    c = np.column_stack([r["media"](v) for v in xyz.T])
    c /= np.linalg.norm(c,axis=1)[:,None]
    raio = np.deg2rad(4)
    ell = np.arange(lmax+1)
    x = np.sqrt(ell*(ell+1)*hp.nside2pixarea(32)/np.pi)
    janela = np.ones_like(x)
    janela[1:] = 2*j1(x[1:])/x[1:]
    nbin = 65536
    hist = np.zeros((2,15,nbin+1))
    for ini in range(0,n,192):
        sl = slice(ini,ini+192)
        theta = np.arccos((c[sl]@c.T).clip(-1,1))
        idx = (theta*(nbin/np.pi)).clip(0,nbin-1e-10)
        j = idx.astype(int)
        r1 = idx-j
        for a in range(2):
            M = H[a,sl]*(theta>raio)
            for k,(i,l) in enumerate(pares):
                v = M*frac[sl,i,None]*frac[:,l]*(2 if i!=l else 1)
                hist[a,k,:-1] += np.bincount(j.ravel(),(v*(1-r1)).ravel(),minlength=nbin)
                hist[a,k,1:] += np.bincount(j.ravel(),(v*r1).ravel(),minlength=nbin)
    rot = (hist@legvander(np.cos(np.linspace(0,np.pi,nbin+1)),lmax))*janela**2
    print("pares distantes",flush=True)
    # Pares próximos somados com os quintis de cada filho em 256.
    viz = cKDTree(c).query_pairs(2*np.sin(raio/2),output_type="ndarray")
    viz = np.vstack((viz,np.repeat(np.arange(n)[:,None],2,axis=1)))
    limite = 1-np.cos(raio+4*hp.max_pixrad(32))
    nbin = 65536
    hist = np.zeros((2,15*(nbin+1)))
    ind = hp.ring2nest(256,u["hpix"])%64
    pos = np.zeros((n,64,3))
    a = np.zeros((n,64))
    g = np.zeros((n,64),int)
    pos[inv,ind], a[inv,ind], g[inv,ind] = xyz,w,q
    k = np.zeros((5,5),int)
    k[tuple(pares.T)]=k[tuple(pares.T[::-1])]=np.arange(15)
    for ini in range(0,len(viz),192):
        i,j = viz[ini:ini+192].T
        dt = 1-pos[i]@pos[j].transpose(0,2,1)
        val = (dt*(nbin/limite)).clip(0,nbin-1e-10)
        b = val.astype(int)
        t = val-b
        idx = (b+(nbin+1)*k[g[i,:,None],g[j,None,:]]).ravel()
        w0 = a[i,:,None]*a[j,None,:]
        for l in range(2):
            v = w0*(H[l,i,j]*np.where(i==j,1,2))[:,None,None]
            hist[l] += np.bincount(idx,(v*(1-t)).ravel(),minlength=hist.shape[1])
            hist[l] += np.bincount(idx+1,(v*t).ravel(),minlength=hist.shape[1])
    rot += hist.reshape(2,15,-1)@legvander(1-np.linspace(0,limite,nbin+1),lmax)
    return rot*((2*ell+1)/(4*np.pi))


def main():
    t = ler()
    u,r,_ = geometria(t,"sul")
    with np.load(OUT/"mascaras.npz") as g:
        cl,pares,deriv,kernel = (g[k] for k in ("cl","pares","deriv","kernel"))
    H,F = scores(u,r,cl,deriv)
    print("F",F,flush=True)
    q,_ = P.quintis(t["visitas"][:,1],u["fpix"])
    T = histograma(u,r,q,pares,H,len(cl)-1)*cl
    teste = T.sum(1)@np.column_stack([np.ones(len(cl)),deriv*(np.arange(len(cl))<=30)])
    print("checagem",teste,teste/F-1,flush=True)
    np.testing.assert_allclose(teste,F,rtol=1e-4)
    np.savez(OUT/"resposta.npz",T=T,F=F,pares=pares,teste=teste)
    res = []
    with np.load(OUT/"janelas.npz") as g:
        area = g["area"]
        for nome in g.files:
            if "_" not in nome:
                continue
            B = espectros(g[nome],area,kernel,pares)
            b = B.reshape(len(B),-1)@T.reshape(2,-1).T
            cov = np.linalg.inv(F)
            v = np.c_[b[:,0]/F[0,0],b@cov]
            linha = dict(modelo=nome)
            for x,k,e in zip(v.T,("A_fixo","A","fnl"),np.r_[1/np.sqrt(F[0,0]),np.sqrt(cov.diagonal())]):
                linha.update({k:x[0],"ep_"+k:P.ep_jack(x[1:]),"sigma_"+k:e,
                              "jk_"+k:x[0]-(len(x)-2)*(x[1:].mean()-x[0])})
            res.append(linha)
    pd.DataFrame(res).to_csv(OUT/"deslocamento_pixel.csv",index=False)


if __name__=="__main__":
    main()
