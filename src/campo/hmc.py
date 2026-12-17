"""HMC do log da intensidade de galáxias em JAX, com massa diagonal fixa."""
import ctypes
from .dados import OUT
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)


biblioteca = OUT/'cache/esparsa.so'
if biblioteca.exists():
    lib = ctypes.CDLL(str(biblioteca))
    jax.ffi.register_ffi_target('produto_c4', jax.ffi.pycapsule(lib.produto_c4))


def stencil(d):
    """Compacta a vizinhança em linhas para o produto esparso em CPU."""
    d = d.tocsr()
    l = np.diff(d.indptr)
    i = np.repeat(np.arange(len(l)), l)
    j = np.arange(len(i))-d.indptr[i]
    ind = np.zeros((len(l), max(l)), np.int32)
    val = np.zeros_like(ind, float)
    ind[i, j], val[i, j] = d.indices, d.data
    return ind, val


def aplicar(st, z):
    i, w = st
    return jnp.sum(w[:, :, None]*z[i], axis=1)


def energia(y, a, p, n, fixa):
    d, dt, l, g, e, v = fixa
    z = y+v*(a-1.)
    if dt is None:
        op = jax.ffi.ffi_call('produto_c4', jax.ShapeDtypeStruct(z.shape, z.dtype))
        q0 = op(*d, z)
    else:
        q0 = aplicar(dt, aplicar(d, z))
    q = (q0-l@(l.T@z))/a
    gal = jnp.exp(y-v)
    t = gal+g*p
    u = jnp.sum(.5*z*q+e*t-n*jnp.log(t), axis=0)
    return u, q+gal*(e-n/t)


@jax.jit
def proposta(y, a, p, n, fixa, massa_inv, vel, h, passos):
    """Integrador simétrico de dois estágios, com correção de Metropolis."""
    lam = .1931833275037836
    dt = h*massa_inv
    u0, grad = energia(y, a, p, n, fixa)
    def passo(i, estado):
        x, r, _, gx = estado
        r = r-lam*dt*gx
        x = x+.5*dt*r
        _, g = energia(x, a, p, n, fixa)
        r = r-(1-2*lam)*dt*g
        x = x+.5*dt*r
        u, gx = energia(x, a, p, n, fixa)
        return x, r-lam*dt*gx, u, gx
    yp, rp, up, _ = jax.lax.fori_loop(0, passos, passo, (y, vel, u0, grad))
    return yp, u0-up+.5*jnp.sum(vel**2-rp**2, axis=0)


class Campo:
    def __init__(self, m, n):
        if biblioteca.exists() and n.shape[1] in (1,2,3,4,5,8,10,16):
            d, dt = (m.D.data, m.D.indices.astype('i4'), m.D.indptr.astype('i4')), None
        else:
            d, dt = stencil(m.D), stencil(m.D.T)
        self.fixa = jax.device_put((d, dt, m.L,
                                    m.g[:, None], m.e[:, None], m.v0[:, None]))
        self.massa_inv = jax.device_put(1./np.sqrt(m.diag[:, None]+.5*(n+m.e[:, None])))
        self.n = jax.device_put(n)

    def passo(self, y, a, p, rng, h, passos):
        vel = rng.standard_normal(y.shape)
        yp, ratio = proposta(y, a, p, self.n, self.fixa, self.massa_inv, vel, h, passos)
        ratio = np.asarray(ratio)
        aceita = np.log(rng.random(len(p))) < ratio
        return np.where(aceita, np.asarray(yp), y), aceita, ratio
