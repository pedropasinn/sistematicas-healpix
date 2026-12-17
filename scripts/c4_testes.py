"""Checagens numéricas com os mesmos operadores do lote."""
from c4_rodar import OUT
import numpy as np
from scipy.integrate import quad
from scipy.special import expit

from src.campo.hmc import energia, Campo, proposta, stencil
from src.campo.posterior import Modelo, log_peso_spike, transporte


def verificar(ns):
    m = Modelo(ns, 'restrito')
    g = m.g
    n = m.n[:, :4, 2].astype(float)
    rng = np.random.default_rng(460)
    y = rng.normal(0., .15, n.shape)
    dy = rng.normal(size=y.shape)
    a = np.linspace(.85, 1.15, 4)
    p = np.array([0., .01, .035, .07])
    campo = Campo(m, n)
    def potencial(y):
        z = y+m.v0[:, None]*(a-1)
        gal = np.exp(y-m.v0[:, None])
        t = gal+g[:, None]*p
        return np.sum(.5*z*m.P(z)/a+m.e[:, None]*t-n*np.log(t), axis=0)
    e, grad = energia(y, a, p, n, campo.fixa)
    np.testing.assert_allclose(e, potencial(y), rtol=1e-11)
    alternativo = (stencil(m.D), stencil(m.D.T), *campo.fixa[2:])
    import jax
    _, grad2 = energia(y, a, p, n, jax.device_put(alternativo))
    np.testing.assert_allclose(grad, grad2, atol=1.e-10)
    h = 1e-5
    fd = (potencial(y+h*dy)-potencial(y-h*dy))/(2*h)
    erro = np.max(np.abs((grad*dy).sum(axis=0)-fd)/np.maximum(1., abs(fd)))
    assert erro < 1.e-5, erro
    # Log da razão de aceitação, incluindo a energia cinética.
    v = rng.normal(size=y.shape)
    eps = .2
    passo = campo.massa_inv*eps
    yp, ratio = proposta(y, a, p, n, campo.fixa, campo.massa_inv, v, eps, 1)
    lam = .1931833275037836
    v1 = v-lam*passo*grad
    mid = y+.5*passo*v1
    vm = v1-(1-2*lam)*passo*energia(mid, a, p, n, campo.fixa)[1]
    vp = vm-lam*passo*energia(yp, a, p, n, campo.fixa)[1]
    y2, r2 = proposta(yp, a, p, n, campo.fixa, campo.massa_inv, -vp, eps, 1)
    np.testing.assert_allclose(y2, y, atol=1e-11)
    np.testing.assert_allclose(ratio+r2, 0., atol=1e-8)
    # Mudança de coordenadas conjunta. Compara a forma de baixo posto com
    # a densidade completa do campo mais o jacobiano em N+1 dimensões.
    pp = p[::-1].copy()
    h = pp-p
    yy, aa, dif = transporte(m, y, a, p, pp, h)
    rec, orig, inv = transporte(m, yy, aa, pp, p, -h)
    np.testing.assert_allclose(rec, y, atol=1.e-12)
    np.testing.assert_allclose(orig, a, atol=1.e-12)
    np.testing.assert_allclose(inv+dif, 0., atol=1.e-8)
    def prior(y, a):
        z = y + (a-1)*m.v0[:,None]
        return -(m.alpha+1)*np.log(a)-.5*(m.P(z)*z).sum(axis=0)/a
    np.testing.assert_allclose(dif, prior(yy,aa)-prior(y,a)+(len(y)+2)*h, atol=1e-7)
    for mu in (-.015, 0., .025, .13):
        sd = .007
        integral = quad(lambda v: np.exp(-.5*((v-mu)/sd)**2), 0., .15)[0]
        odds = np.exp(-.5*(mu/sd)**2)*.15/integral
        np.testing.assert_allclose(log_peso_spike(mu, sd, .15, .5), np.log(odds), atol=1.e-9)
    print('Erro relativo máximo do gradiente', erro)
    print('Reversibilidade, transporte, precisão, massa da proposta e gradiente OK')
    for nome in ['estelar','restrito','livre']:
        modelo = Modelo(ns, nome)
        print(nome, 'escala de erro em p só pela média, sem Poisson', modelo.gg**(-.5))


if __name__=='__main__':
    import sys
    verificar(int(sys.argv[1]) if len(sys.argv)>1 else 64)
