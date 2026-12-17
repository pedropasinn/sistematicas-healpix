"""Contextos espaciais, GLS e penalização de variância. Só dados simulados no ajuste."""
from pathlib import Path

import healpy as hp
import numpy as np
from scipy.special import softmax

from src import vazamento as V
from . import entrada as E, modelo as M
from .medidas import variancias

ROOT = Path(__file__).resolve().parents[2]
C5 = ROOT/"saidas/c5"
H5 = C5/"principal/ns64"


def carregar(arquivo):
    with np.load(arquivo) as z:
        return dict(z)


def dados_base(out):
    t, r = E.entrada(out, 64)
    a = carregar(H5/"contexto.npz")
    np.testing.assert_array_equal(a["hpix"], r["hpix"])
    q, w = a["q"], a["w"]
    np.testing.assert_allclose(w, r["e"]/r["e"].sum())
    ck = carregar(H5/"checkpoint.npz")
    assert int(ck["pronto"]) == 1536
    s = ck["momentos"][1::2]/3072
    return t, r, q, w, s


def campos(t, r, pasta=C5, inicio=10000, n=1920):
    # Só leitura. Não acionar o construtor de banco da rodada anterior.
    chave = E.assinatura(t["hpix"], t["fpix"], t["cg"], r["hpix"])
    pasta = pasta/("delta_"+chave[:16])
    for k in range(inicio, inicio+n, 32):
        z = carregar(pasta/f"{k}_32.npz")
        assert str(z["chave"]) == chave
        yield k, z["delta"]


def nulos(t, r):
    rng = np.random.default_rng(71001)
    return np.vstack([rng.poisson((1+d)*r["e"]).astype(np.float32)
                      for _, d in campos(t, r)])


def modelo(s, ruido, grupos=M.GRUPOS, penalidade=0.):
    inv = np.linalg.inv(s+ruido)
    return dict(filtro=s@np.linalg.inv(s+ruido+penalidade),
                vantagem=np.linalg.inv(ruido)-inv,
                custo=np.linalg.slogdet(s+ruido)[1]-np.linalg.slogdet(ruido)[1],
                grupos=np.array(grupos))


def divisao(r, k):
    pais = V.pais(r["hpix"], r["nside"], 8)
    unicos, inv = np.unique(pais, return_inverse=True)
    return np.random.default_rng(42).integers(0, k, len(unicos))[inv]


def dual(q, e, precisao):
    """D = C⁻¹ X (Xᵀ C⁻¹ X)⁻¹, incluindo monopolo. C⁻¹ pode ter linhas nulas."""
    x = np.column_stack([np.ones(len(q)), q])
    a = precisao(x)
    d = np.linalg.solve((x.T@a).T, a.T).T
    np.testing.assert_allclose(x.T@d, np.eye(x.shape[1]), atol=2.e-8)
    return d/e[:, None]


def contexto(n, d):
    a = n@d
    return a[:, 1:]/a[:, :1]


def ajustar_contextos(n, e, s, partes, nt=1536):
    """Reestimar o ruído e limitar o máximo dos escores por céu nos 384 reservados."""
    escores, ajustes = [], []
    for idx, d, proj in partes:
        c = n(d) if callable(n) else contexto(n, d)
        cov = c[:nt].T@c[:nt]/nt
        poisson = d[:, 1:].T@(e[:, None]*d[:, 1:])
        ruido = .8*cov + .2*poisson*np.trace(cov)/np.trace(poisson)
        m = modelo(proj.T@s@proj, ruido)
        m["filtro"] = s@proj@np.linalg.inv(proj.T@s@proj+ruido)
        escores.append(M.evidencia(c[nt:], m)[1])
        ajustes.append((idx, d, m))
    limiar = max(0., np.quantile(np.max(escores, axis=0), .99, method="higher"))
    for _, _, m in ajustes:
        m["limiar"] = limiar
    return ajustes


def cruzado(r, q, n, s, k, nt=1536):
    parte = divisao(r, k)
    e = r["e"]
    def gerar():
        for j in range(k):
            teste = parte == j
            a = e*~teste
            a /= a.sum()
            x = q-a@q
            lam, u = np.linalg.eigh(x.T@(a[:,None]*x))
            ok = lam > 1.e-7
            d = np.column_stack([a, a[:,None]*(x@u[:,ok])/lam[ok]])/e[:,None]
            np.testing.assert_allclose(q.T@(e[:,None]*d[:,1:]), u[:,ok], atol=1.e-7)
            print("Partição", k, j, "posto observado", ok.sum(), flush=True)
            yield teste, d, u[:,ok]
    return ajustar_contextos(n, e, s, gerar(), nt)


def aplicar(n, q, w, ajustes):
    p = np.ones_like(n, dtype=float)
    ativo = np.zeros(len(n))
    for idx, d, m in ajustes:
        c = contexto(n, d)
        logbf, esc = M.evidencia(c, m)
        b = np.einsum("bk,kij,bj->bi", softmax(logbf, axis=1), m["filtro"], c)
        on = esc > m["limiar"]
        p[:, idx] += (b*on[:, None])@q[idx].T
        ativo += on*w[idx].sum()
    p = np.maximum(p, .1)
    return p/(p@w)[:, None], ativo


def gls(t, r, q, n, s):
    """C = Y Cl Yᵀ + diag(variância não resolvida + Poisson), sem usar δ observado."""
    from scipy.sparse.linalg import LinearOperator, cg
    from scipy.special import j1
    ns, e, h = r["nside"], r["e"], r["hpix"]
    ell = np.arange(3*ns)
    area = hp.nside2pixarea(ns)
    x = np.sqrt(ell*(ell+1)*area/np.pi)
    janela = np.ones_like(x)
    janela[1:] = 2*j1(x[1:])/x[1:]
    cl = t["cl"][:len(ell)]*janela**2
    var = variancias(t,r)
    diag = cl@(2*ell+1)/(4*np.pi)
    # A parcela harmônica não pode exceder a variância do pai mais completo.
    cl *= min(1., var.min()/diag)
    branco = 1/e+np.maximum(0., var-cl@(2*ell+1)/(4*np.pi))
    cheio = np.zeros(hp.nside2npix(ns))
    def produto(u):
        cheio[h] = u
        a = hp.map2alm(cheio, lmax=ell[-1], iter=0, pol=False)
        hp.almxfl(a, cl/area, inplace=True)
        return hp.alm2map(a, ns, pol=False)[h]+branco*u
    op = LinearOperator((len(e),)*2, matvec=produto, dtype=float)
    pre = LinearOperator(op.shape, matvec=lambda u: u/(1/e+var), dtype=float)
    def resolver(X):
        z = np.empty_like(X)
        for j, b in enumerate(X.T):
            z[:, j], info = cg(op, b, rtol=1.e-6, M=pre, maxiter=150)
            if info:
                raise ArithmeticError(f"GLS sem convergência na coluna {j}")
        return z
    d = dual(q, e, resolver)
    return ajustar_contextos(n, e, s, [(np.ones(len(e), bool), d, np.eye(q.shape[1]))])


def sortear(base, w, g, rng, grupos, visitas=None):
    """Prior de H5, com F total também disponível como injeção multiplicativa."""
    n = len(grupos)
    peso = M.pesos_grupos()[np.minimum(grupos, 6)]
    y = (rng.normal(size=peso.shape)*peso)@base.T
    novo = grupos == 7
    if novo.any():
        y[novo] = rng.normal(size=(novo.sum(), 2))@visitas.T
    y /= np.sqrt(y**2@w)[:,None]
    intr = grupos == 6
    amp = rng.uniform(.012, .09, n)
    amp[intr] = rng.uniform(.002, .015, intr.sum())
    z = .55*np.tanh(y*amp[:,None]/.55)
    f = 1+z-(z@w)[:,None]
    extra = np.zeros_like(f)
    if intr.any():
        frac = rng.uniform(.005, .085, (intr.sum(), 1))
        estrelas = g**rng.uniform(.65, 1.4, (intr.sum(), 1))
        extra[intr] = frac*estrelas/(estrelas@w)[:,None]
        f[intr] *= 1-frac
    return f, extra


def invariancia(t, r, q, w, base, g):
    """Traço da covariância das saídas por grupo, via covariância dentro de F."""
    rng = np.random.default_rng(72003)
    soma = np.zeros((7, q.shape[1], q.shape[1]))
    for _, d in campos(t, r, n=1536):
        for j in range(7):
            f, extra = sortear(base, w, g, rng, np.full(8, j))
            taxa = r["e"]*((1+d.reshape(8, 4, -1))*f[:,None,:]+extra[:,None,:])
            n = rng.poisson(taxa).reshape(32, -1)
            c = (n/n.sum(1, keepdims=True)-w)@q
            a = c.reshape(8, 4, -1)
            a -= a.mean(1, keepdims=True)
            z = a.reshape(32, -1)
            soma[j] += z.T@z
    return soma/(384*3)


def p10(t, r, w):
    """Únicos atributos adicionais. Zero fora do suporte após centrar no Sul."""
    with np.load(ROOT/"saidas/c3/atributos.npz") as a:
        m = np.isin(t["hpix"], a["hpix"])
        np.testing.assert_array_equal(t["hpix"][m], a["hpix"])
        nomes = list(a["nomes"])
        x = a["x"][:, [nomes.index("seeing_q10_"+b) for b in "rz"]]
    v = np.zeros((len(m), 2))
    v[m] = x-np.average(x, weights=t["fpix"][m], axis=0)
    visitas = np.column_stack([r["media"](z) for z in v.T])
    return M.padronizar(visitas, w)


def extensao(t, r, q, w, s, nome):
    ck = carregar(H5/"checkpoint.npz")["momentos"]
    c0 = ck[0]/1536
    N = .4*(c0+ck[2::2].mean(0)/3072)+.2*np.eye(len(c0))*np.trace(c0)/len(c0)
    _, base, g = M.dicionario(t, r)
    if nome == "invariante":
        dentro = invariancia(t, r, q, w, base, g)
        m = modelo(s, N, penalidade=2*dentro)
        m["limiar"] = carregar(H5/"largo.npz")["limiar"]
        m["dentro"] = dentro
        return q, m
    visitas = p10(t, r, w)
    residuo = visitas-q@(q.T@(w[:,None]*visitas))
    q = np.column_stack([q, M.ortogonalizar(residuo, w)])
    np.testing.assert_allclose(q.T@(w[:,None]*q), np.eye(q.shape[1]), atol=1.e-8)
    s = np.pad(s, ((0,1),(0,2),(0,2)))
    rng = np.random.default_rng(72004)
    for _ in range(96):
        f, _ = sortear(base, w, g, rng, np.full(32, 7), visitas)
        u = ((f-1)*w)@q
        s[-1] += u.T@u/3072
    n = nulos(t, r)
    c = (n/n.sum(1, keepdims=True, dtype=float)-w)@q
    novo = c[:1536].T@c[:1536]/1536
    ruido = np.zeros_like(novo)
    ruido[:-2,:-2] = N
    ruido[-2:,-2:] = novo[-2:,-2:]
    ruido[:-2,-2:] = .4*novo[:-2,-2:]
    ruido[-2:,:-2] = ruido[:-2,-2:].T
    np.linalg.cholesky(ruido)
    m = modelo(s, ruido, M.GRUPOS+("visitas",))
    esc = M.evidencia(c[1536:], m)[1]
    m["limiar"] = max(0., np.quantile(esc, .99, method="higher"))
    return q, m
