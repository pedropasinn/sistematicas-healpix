"""Detector C10 e extensão regional, treinados uma vez por geometria."""
import healpy as hp
import numpy as np
from scipy.special import gammaincc, sph_harm_y
from src.simtreino import modelo as M
from . import detector as D

MAPAS = 136


def dicionario(t, r, w):
    z, nomes, borda = D.candidatos(r,w)
    nomes = nomes[:MAPAS]
    col = [z[:,:borda[MAPAS]]]
    borda = list(borda[:MAPAS+1])
    th, ph = hp.pix2ang(r["nside"],r["hpix"])
    for reg in ("norte","decals","des"):
        a = r["media"]((t["regiao"]==reg).astype(float))
        for l in (1,2,3):
            h = sph_harm_y(l,np.arange(l+1)[:,None],th,ph)
            u = np.column_stack([h.real.T,h[1:].imag.T])
            u = a[:,None]*(u-np.average(u,weights=w*a,axis=0))
            v = M.ortogonalizar(u,w)
            assert v.shape[1] == 2*l+1
            nomes.append(f"{reg}_L{l}")
            col.append(v)
            borda.append(borda[-1]+v.shape[1])
    return np.column_stack(col), nomes, np.array(borda)


def escores(n, t, treino):
    return (n.astype(np.float32,copy=False)@t)/(n@treino)[:,None]


def ajustar(n,z,borda,d,e,nt):
    t,a = D.residuos(d,e,z)
    treino = (a>0).astype(float)
    tf = t.astype(np.float32)
    b = escores(n,tf,treino)
    grupos = []
    for k,(i,j) in enumerate(zip(borda,borda[1:])):
        x = b[:nt,i:j]
        inv = np.linalg.pinv(np.cov(x.T),rcond=1.e-7)
        gram = t[:,i:j].T@(a[:,None]*t[:,i:j])
        ridge = .002 if k<MAPAS else .02
        grupos.append((i,j,x.mean(0),inv,np.linalg.inv(gram+ridge*np.eye(j-i))))
    return (tf,treino,grupos),medir(b,grupos)[0]


def medir(b,grupos):
    valores = []
    coef = np.empty_like(b)
    for i,j,media,inv,reg in grupos:
        x = b[:,i:j]-media
        q = np.sum(x*(x@inv),axis=1)
        if j-i==2:
            v = q
        elif j-i==4:
            v = q-2*np.log1p(q/2)
        else:
            # Cauda de χ² de grau ímpar, com expansão assintótica para evitar log(0).
            v = -2*np.log(np.maximum(gammaincc((j-i)/2,q/2),1.e-300))
            alto = q>1300
            if alto.any():
                from scipy.special import gammaln
                s = (j-i)/2
                u = q[alto]/2
                v[alto] = 2*(u-(s-1)*np.log(u)+gammaln(s)-np.log1p((s-1)/u))
        valores.append(v)
        coef[:,i:j] = b[:,i:j]@reg
    return np.column_stack(valores),coef


def atributos(x,p,w,escolha):
    """Somente observáveis. Peso antigo atenuado pela fração de expansão."""
    frac = (escolha>=0).mean(0)
    reg = (escolha>=MAPAS).mean(0)
    amp = np.sqrt((p-1)**2@w)
    u = (amp-.04)/.04
    return np.column_stack([x*(1-frac[:,None]),frac-reg,reg,
                            (frac-reg)*u,reg*u,4*frac*(1-frac)])
