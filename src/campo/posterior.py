"""Hierarquia Poisson-lognormal e marginalização dos coeficientes do GAM."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.special import log_ndtr, ndtr, ndtri

from .dados import OUT


@dataclass
class Modelo:
    ns: int
    nome: str
    pasta: Path | None = None

    def __post_init__(self):
        pasta = self.pasta if self.pasta is not None else OUT/f'ns{self.ns}'
        self.D = sparse.load_npz(pasta/'D.npz')
        with np.load(pasta/'dados.npz') as arq:
            for k in ('g', 'v', 'n', 'x', 'e', 'h'):
                setattr(self, k, arq[k])
        # y = log(taxa de galáxias / exposição) + v/2.
        # y+(a-1)v/2 = X b + campo, Cov(campo) ≈ a (DᵀD)^−1.
        # Intercepto uniforme em [-1,1]. Integração gaussiana sem corte
        # nas caudas, válida quando a distância às bordas excede 10 sigma.
        # b_j | a ~ N(0, a sigma_j²) nos demais mapas.
        x = np.ones((len(self.g), 1))
        prec = np.zeros(1)
        if self.nome in ('restrito', 'livre', 'oraculo'):
            x = np.c_[x, self.x]
            prec = np.r_[prec, 1/np.r_[np.full(11, .12), .08, .08, .05]**2]
        if self.nome == 'livre':
            x = np.c_[x, self.g-1.]
            prec = np.r_[prec, 1/.08**2]
        if self.nome not in ('referencia', 'restrito', 'livre', 'oraculo', 'estelar'):
            raise ValueError(self.nome)
        self.X = x
        z = self.D@x
        chol = cholesky(z.T@z+np.diag(prec), lower=True)
        qx = self.D.T@z
        self.L = solve_triangular(chol, qx.T, lower=True).T.copy()
        self.B = cho_solve((chol, True), qx.T)
        self.cov_b = cho_solve((chol, True), np.eye(len(prec)))
        self.area = self.e/self.e.sum()
        self.v0 = self.v/2
        self.pv = self.P(self.v0)
        self.pg = self.P(self.g)
        self.r = self.v0@self.pv
        self.gg = self.g@self.pg
        self.alpha = (len(self.g)-1)/2  # prior 1/a no intervalo [1/4,4]
        self.diag = np.asarray(self.D.power(2).sum(axis=0)).ravel()
        self.vref = self.area@self.v

    def P(self, y):
        return self.D.T@(self.D@y)-self.L@(self.L.T@y)

    def amplitude(self, a):
        """Razão da variância do contraste no pixel de variância log típica."""
        return np.expm1(a*self.vref)/np.expm1(self.vref)


def log_peso_spike(mu, sd, teto, prob):
    """Log das chances de p=0 contra slab uniforme no núcleo normal local."""
    lo, hi = -mu/sd, (teto-mu)/sd
    # Escolhe a cauda em que a subtração das CDFs é bem condicionada.
    a, b = np.where(lo>0, -lo, hi), np.where(lo>0, -hi, lo)
    logz = log_ndtr(a) + np.log(-np.expm1(log_ndtr(b)-log_ndtr(a)))
    return np.log(prob/(1-prob)*teto/np.sqrt(2*np.pi)/sd)-.5*lo**2-logz


def propor(mu, sd, teto, prob, rng):
    """Mistura de átomo e normal truncada, inclusive em cauda."""
    logodds = log_peso_spike(mu, sd, teto, prob)
    u = rng.random(len(mu))
    sinal = np.where(mu < 0, -1, 1)
    a = ndtr(-sinal*mu/sd)
    b = ndtr(sinal*(teto-mu)/sd)
    z = ndtri(np.clip(a+(b-a)*u, 1e-300, 1-1.e-15))
    candidato = np.clip(mu+sd*sinal*z, 0, teto)
    return np.where(np.log(rng.random(len(mu))) < -np.logaddexp(0, -logodds), 0., candidato)


def atualizar_p(m, n, y, a, p, rng, prob=.5, teto=.15):
    """MH transporta y em −Δp G, preservando aproximadamente a média total.

    A proposta usa a curvatura local adaptada no estado de partida. O quociente
    reverso inclui normalização e massa em zero. Jacobiano da translação = 1.
    """
    g = m.g[:, None]
    pg = m.pg@(y+m.v0[:, None]*(a-1.))
    def local(y, p, pg):
        u = np.exp(y-m.v0[:, None])
        t = u+g*p
        dt = g*(1.-u)
        res = n/t-m.e[:, None]
        grad = (res*dt).sum(axis=0) + pg/a
        curv = m.gg/a + (n*(dt/t)**2-res*g*g*u).sum(axis=0)
        sd = 1./np.sqrt(np.maximum(curv, 1000.))
        mu = p+grad*sd**2
        return t, mu, sd
    t, mu, sd = local(y, p, pg)
    novo = propor(mu, sd, teto, prob, rng)
    dp = novo-p
    yp = y-g*dp
    tp, mup, sdp = local(yp, novo, pg-m.gg*dp)
    # Densidade da transição relativamente à medida a priori (mista).
    def logq(x, mu, sd):
        odds = log_peso_spike(mu, sd, teto, prob)
        return -.5*x*(x-2*mu)/sd**2-np.logaddexp(0., -odds)
    ratio = (n*np.log(tp/t)-m.e[:, None]*(tp-t)).sum(axis=0)
    ratio += (pg-.5*m.gg*dp)*dp/a + logq(p, mup, sdp)-logq(novo, mu, sd)
    aceita = np.log(rng.random(len(p))) < ratio
    return np.where(aceita, yp, y), np.where(aceita, novo, p), aceita


def atualizar_a(m, y, a, rng):
    """MH de independência para a|y com correção exata da média lognormal.

    Densidade proporcional a a^(-alpha-1) exp[-(q/a+r*a)/2].
    A inversa-gama proposta iguala o declive do termo r*a em a=1.
    """
    k = y-m.v0[:, None]
    q = np.sum(k*m.P(k), axis=0)
    escala = .5*(q-m.r)
    if np.any(escala <= 0):
        raise ValueError('Inicialização degenerada da escala')
    proposta = escala/rng.gamma(m.alpha, size=len(a))
    ratio = -.5*m.r*(proposta+1/proposta-a-1/a)
    aceita = (np.log(rng.random(len(a))) < ratio) & (proposta >= .25) & (proposta <= 4)
    return np.where(aceita, proposta, a), aceita, escala/(m.alpha-1)


def transporte(m, y, a, p, pp, h):
    """Mantém ((y+(a−1)v/2)+pG)/√a, com a' = a exp(2h).

    Retorna o novo estado e a diferença de log prior com o jacobiano,
    sem o fator discreto/contínuo de p. O prior 1/a e o determinante
    a^(-(N-1)/2) cancelam quase todo o jacobiano exp((N+2)h).
    """
    r = np.exp(h)
    z = y+(a-1)*m.v0[:, None]
    aa = a*r*r
    c = p-pp/r
    yy = r*(z+c*m.g[:, None])-(aa-1)*m.v0[:, None]
    dif = h-c*(m.pg@z+.5*c*m.gg)/a
    return yy, aa, dif


def intercalar(m, n, y, a, p, prob, rng):
    """Passos não centrados de Metropolis, mantendo o mesmo alvo.

    Primeiro move a amplitude mantendo p. Depois tenta um salto global,
    inclusive entre zero e a parte contínua, acompanhando a degenerescência
    d log A ~ 2 dp. Proposta exponencial independe da fração injetada.
    """
    u = np.exp(y-m.v0[:, None])+p*m.g[:, None]
    aceites = []
    for conjunto in (False, True):
        if conjunto:
            teto, s = .15, .05
            massa = min(prob, .15)
            norm = -np.expm1(-teto/s)
            pp = -s*np.log1p(-rng.random(len(a))*norm)
            pp[rng.random(len(a)) < massa] = 0.
            h = pp-p
            def prior_proposta(x):
                return np.where(x==0, np.log(prob/massa),
                                x/s+np.log(s*norm*(1-prob)/((1-massa)*teto)))
            correcao = prior_proposta(pp)-prior_proposta(p)
        else:
            pp = p
            h = rng.normal(scale=.005, size=len(a))
            correcao = 0.
        yy, aa, dif = transporte(m, y, a, p, pp, h)
        v = np.exp(yy-m.v0[:, None])+pp*m.g[:, None]
        ratio = dif+correcao+(n*np.log(v/u)-m.e[:, None]*(v-u)).sum(axis=0)
        ok = (np.log(rng.random(len(a))) < ratio)&(aa>=.25)&(aa<=4)
        aceites.append(ok & (h!=0))
        y, u = np.where(ok, yy, y), np.where(ok, v, u)
        a, p = np.where(ok, aa, a), np.where(ok, pp, p)
    return y, a, p, aceites
