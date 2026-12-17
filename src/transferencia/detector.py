"""Teste máximo de resíduos e expansão local a cada complemento de CF5."""
from itertools import combinations
import healpy as hp
import numpy as np
from scipy.special import softmax
from src.simtreino import modelo as M, contexto as C


def candidatos(r,w):
    x = M.padronizar(r["s"],w)
    u = np.tanh(2*(x[:,:,None]-np.array([-.45,.45])))
    u -= np.einsum("i,ijk->jk",w,u)
    nomes = list(r["nomes"])
    col = list(u.transpose(1,0,2))
    for i,j in combinations(range(16),2):
        nomes.append(r["nomes"][i]+"*"+r["nomes"][j])
        col.append((u[:,i,:,None]*u[:,j,None,:]).reshape(len(w),4))
    ra = hp.pix2ang(r["nside"],r["hpix"])[1]
    for j in range(1,33):
        nomes.append(f"RA_{j}")
        col.append(np.column_stack([np.sin(j*ra),np.cos(j*ra)]))
    borda = np.cumsum([0]+[a.shape[1] for a in col])
    return M.padronizar(np.column_stack(col),w), nomes, borda


def residuos(d, e, z):
    # D inclui monopolo. A projeção depende apenas dos mapas e áreas do treino.
    a = d[:,0]*e
    t = z-a@z
    u = d[:,1:]*e[:,None]
    t -= u@((u.T@t)/(np.sum(u*u/np.where(a>0,a,1)[:,None],axis=0)[:,None]))/np.where(a>0,a,1)[:,None]
    t[a==0] = 0
    return t, a


def medir(n,z,borda,d,e,nt):
    """Ranqueia por cauda de χ² nominal. O corte final é empírico."""
    t,a = residuos(d,e,z)
    np.testing.assert_allclose((d*e[:,None]).T@t,0.,atol=1.e-7)
    score = (n@t.astype(np.float32)).astype(float)/(n@(a>0).astype(float))[:,None]
    qui, ajustes = [], []
    for i,j in zip(borda,borda[1:]):
        b = score[:,i:j]
        cov = np.cov(b[:nt].T)
        v = b-b[:nt].mean(0)
        chi = np.sum(v*(v@np.linalg.pinv(cov,rcond=1.e-7)),axis=1)
        # -2 log p. Grupos com 2 ou 4 graus nominais.
        qui.append(chi if j-i==2 else chi-2*np.log1p(chi/2))
        G = t[:,i:j].T@(a[:,None]*t[:,i:j])
        ajustes.append(b@np.linalg.inv(G+.002*np.eye(j-i)))
    return np.column_stack(qui), np.column_stack(ajustes)


def decisao(est,nt,ncal,ng):
    p = est[:,:,:ng]
    maximo = p.max(axis=(0,2))
    reserva = np.sort(maximo[nt:nt+ncal])
    corte = reserva[int(np.ceil(.95*(ncal+1)))-1]
    return corte,np.where(p.max(axis=2)>corte, p.argmax(axis=2), -1)


def expandir(n,r,q,w,aj,z,borda,escolha,betas):
    """Novo termo somado ao CF5 reestimado após descontar esse termo."""
    p = np.ones_like(n,dtype=float)
    e = r["e"]
    for j,(te,d,m) in enumerate(aj):
        y = n@d
        extra = np.zeros((len(n),te.sum()))
        for k in np.unique(escolha[j]):
            if k<0:
                continue
            ii = escolha[j]==k
            trecho = slice(borda[k],borda[k+1])
            b = betas[j,ii,trecho]
            T = z[:,trecho]
            # Perfil da média condicional com seleção de média global unitária.
            proj = T.T@(e[:,None]*d)
            nb = y[ii,0]/np.maximum(.5,1+b@proj[:,0])
            y[ii] -= nb[:,None]*(b@proj)
            extra[ii] = b@T[te].T
        c = y[:,1:]/y[:,:1]
        logbf,esc = M.evidencia(c,m)
        b = np.einsum("bk,kij,bj->bi",softmax(logbf,axis=1),m["filtro"],c)
        on = esc>m["limiar"]
        p[:,te] += extra + (b*on[:,None])@q[te].T
    p = np.maximum(.1,p)
    return p/(p@w)[:,None]
