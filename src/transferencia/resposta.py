"""Correção de banda diagonal e local por regressão afim regularizada."""
import numpy as np


def media(w,x):
    return w@x


def cov(w,x,y):
    return (w@(x[:,:,None]*y[:,None,:]).reshape(len(x),-1)).reshape(-1,x.shape[1],y.shape[1]) - (
        (w@x)[:,:,None]*(w@y)[:,None,:])


def pesos(contagens, indices):
    w = contagens[:,indices]
    norm = w.sum(1,keepdims=True)
    if not np.all(norm):
        raise ValueError("Amostra vazia no bootstrap")
    return w/norm


def ajustar(x,y,w):
    """Y = intercepto + R X. Ridge de 0,5 em unidades de dispersão do limpo."""
    mx, my = w@x, w@y
    diag = my/mx
    xx, yx = cov(w,x,x), cov(w,y,x)
    sd = np.sqrt(np.maximum(np.diagonal(xx,axis1=1,axis2=2),1.e-30))
    esc = sd[:,:,None]*sd[:,None,:]
    ident = np.eye(x.shape[1])
    reg = xx/esc+.5*ident
    m = (yx/esc+.5*ident*diag[:,:,None])@np.linalg.inv(reg)
    r = m*sd[:,:,None]/sd[:,None,:]
    b = my-(r@mx[:,:,None])[:,:,0]
    # Limitar a amplificação da inversa em coordenadas padronizadas.
    u, d, v = np.linalg.svd(m)
    mi = v.transpose(0,2,1)@((1/np.maximum(d,.10))[:,:,None]*u.transpose(0,2,1))
    inv = mi*sd[:,:,None]/sd[:,None,:]
    return diag,r,b,inv,d[:,-1]


def recuperar(y, fit, modo):
    diag,r,b,inv,_ = fit
    if modo=="bruto":
        return np.broadcast_to(y,(len(diag),*y.shape))
    if modo=="diagonal":
        return y[None,:,:]/diag[:,None,:]
    return (y[None,:,:]-b[:,None,:])@inv.transpose(0,2,1)


def sumario(v):
    return dict(valor=v[0],ep=v[1:].std(ddof=1),inf=np.quantile(v[1:],.025),sup=np.quantile(v[1:],.975))
