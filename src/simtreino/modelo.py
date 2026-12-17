"""Estimador de conjunto com contexto de momentos e regressão por mistura."""
import healpy as hp
import numpy as np
from scipy.special import logsumexp, softmax

from src import dados

GRUPOS = ("inclinacoes", "ambiente", "curva_g", "curva_r", "curva_z", "mista", "intrusos")


def padronizar(x, w):
    z = x - w@x
    return z / np.sqrt(w@(z*z))


def ortogonalizar(x, w):
    z = padronizar(x, w)
    d, u = np.linalg.eigh(z.T@(w[:, None]*z))
    manter = d > 1.e-8
    return z@(u[:, manter]/np.sqrt(d[manter]))


def dicionario(t, r):
    """Avaliar funções não lineares nos filhos evita perder variação intrapixel."""
    import fitsio
    w = r["fpix"]/r["fpix"].sum()
    x = ortogonalizar(r["s"], w)
    assert x.shape[1] == 16
    a = t["fpix"]/t["fpix"].sum()
    def mapa(nome):
        return padronizar(t["s"][:, t["nomes"].index(nome)], a).clip(-3.7, 3.7)
    def agregar(lista):
        return padronizar(np.column_stack([r["media"](v) for v in lista]), w)

    g = fitsio.read(dados.ESTRELAS)
    gaia = np.empty(hp.nside2npix(64))
    gaia[g["HPXPIXEL"]] = g["STARDENS"]
    local = hp.ud_grade(gaia, 256)
    ambiente = [t["regiao"] == k for k in ("des", "decals")]
    ambiente += [mapa("EBV"), mapa("estrelas")]
    for sigma in (.65, 1.55, 2.8):
        halo = hp.smoothing(local, sigma=np.deg2rad(sigma), iter=0, pol=False)
        ambiente.append(padronizar(halo[t["hpix"]], a).clip(-3.7, 3.7))
    meio = agregar(ambiente)
    curvas = []
    for banda in "GRZ":
        prof, psf, obs = [mapa(k+"_"+banda) for k in ("GALDEPTH", "PSFSIZE", "NOBS")]
        col = [mapa("EBV"), prof, psf, obs, prof**2, psf**2, psf*prof, prof*obs]
        col += [np.tanh(1.8*(prof-b)) for b in (-1.2, -.3, .6, 1.5)]
        curvas.append(agregar(col))
    base = np.column_stack([x, meio, *curvas])
    q = ortogonalizar(base, w)
    estrelas = r["s"][:, t["nomes"].index("estrelas")]
    g = estrelas/(w@estrelas)
    return q, base, g


def pesos_grupos():
    """Desvios de coeficientes antes de normalizar a amplitude por céu."""
    escalas = np.zeros((len(GRUPOS), 16+7+3*12))
    escalas[0, :16] = 1
    escalas[1, 16:23] = 1
    for i in range(3):
        escalas[2+i, 23+12*i:35+12*i] = [1, 1, .5, .3, .5, .4, 1, .4, .6, .6, .6, .6]
    escalas[-2, :] = .5
    escalas[-1, 16:23] = 1
    return escalas


def lote(delta, e, q, base, g, escalas, repeticoes, seed):
    """Estatísticas suficientes para as regressões, sem guardar os céus aumentados."""
    import torch
    rng = torch.Generator(device=e.device).manual_seed(seed)
    w = e/e.sum()
    def uniforme(n):
        return torch.rand((n, 1), generator=rng, device=e.device)
    def contexto(taxa):
        n = torch.poisson(taxa, generator=rng)
        return (n/n.sum(1, keepdim=True)-w)@q

    limpo = contexto(e*(1+delta)).double()
    momentos = [limpo.T@limpo]
    d = delta.repeat(repeticoes, 1)
    n = len(d)
    for j, escala in enumerate(escalas):
        coef = torch.randn((n, len(escala)), device=e.device, generator=rng)*escala
        y = coef@base.T
        y = y/torch.sqrt((y.square()@w)[:, None]+1.e-12)
        amp = (.012+.078*uniforme(n)) if j != 6 else (.002+.013*uniforme(n))
        # Resposta limitada, inclusive nas caudas. Não há F linear exato.
        z = .55*torch.tanh(y*amp/.55)
        selecao = 1+z-(z@w)[:, None]
        if j == 6:
            frac = .005+.08*uniforme(n)
            estrelas = g**(.65+.75*uniforme(n))
            extra = frac*estrelas/(estrelas@w)[:, None]
            selecao = (1-frac)*selecao
        else:
            extra = 0.
        alvo = (((selecao+extra-1)*w)@q).double()
        observado = contexto(e*(selecao*(1+d)+extra)).double()
        erro = observado-alvo
        momentos.extend([alvo.T@alvo, erro.T@erro])
    return torch.stack(momentos).cpu().numpy()


def ajustar(momentos, n, repeticoes, indices):
    """Mínimo quadrático em F com resíduos descorrelacionados por simetrização."""
    limpo = momentos[0]/n
    sinal = momentos[1::2][indices]/(n*repeticoes)
    residuo = momentos[2::2][indices].mean(0)/(n*repeticoes)
    # O banco de delta finito torna instáveis as direções de menor variância.
    ruido = .4*limpo + .4*residuo + .2*np.eye(len(limpo))*np.trace(limpo)/len(limpo)
    total = sinal+ruido
    inv = np.linalg.inv(total)
    return dict(filtro=sinal@inv, vantagem=np.linalg.inv(ruido)-inv,
                custo=np.linalg.slogdet(total)[1]-np.linalg.slogdet(ruido)[1],
                grupos=np.array(GRUPOS)[indices])


def evidencia(c, modelo):
    a = np.einsum("bi,kij,bj->bk", c, modelo["vantagem"], c)
    logbf = (a-modelo["custo"])/2
    return logbf, logsumexp(logbf, axis=1)-np.log(logbf.shape[1])


def prever(n, w, q, modelo):
    """Sem ajuste na inferência. Recebe contagens de um ou mais céus, em linhas."""
    n = np.atleast_2d(n)
    c = (n/n.sum(1, keepdims=True)-w)@q
    logbf, escore = evidencia(c, modelo)
    prob = softmax(logbf, axis=1)
    ativo = escore > modelo["limiar"]
    b = np.einsum("bk,kij,bj->bi", prob, modelo["filtro"], c)
    pred = np.maximum(.1, 1+(ativo[:, None]*b)@q.T)
    return pred/(pred@w)[:, None], escore, ativo, prob
