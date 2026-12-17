"""Mocks angulares pareados do bin 1 Main LRG. Todos os índices são RING."""

import camb
import healpy as hp
import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit, j1, roots_legendre

PLANCK18 = dict(H0=67.36, ombh2=0.02237, omch2=0.120, mnu=0.06, tau=0.0544,
                As=2.1e-9, ns=0.9649)
FRACAO_ESPURIA = 0.03


def teoria(z, nz, nside=256, b=2., fnl=0.):
    """C_ell linear apenas de densidade, com e sem janela de pixel.

    Suavização gaussiana de uma amostra em z para estabilizar a spline do
    CAMB. A janela de pixel é a de um disco plano com a mesma área.
    Para PNG local usamos a aproximação de viés universal no z médio,
    D(0)=1, T(0)=1 e k=(ell+1/2)/chi em Mpc^-1. É um teste de resposta
    angular, sem bispectro primordial nem projeção exata de Delta b(k,z).
    """
    if b <= 0 or np.any(nz < 0) or np.sum(nz) <= 0:
        raise ValueError("Verifique o viés e a distribuição de redshift")
    lmax = 3*nside - 1
    ell = np.arange(lmax + 1)
    w = gaussian_filter1d(np.asarray(nz, float), 1.)
    ze = float(np.average(z, weights=w))
    p = camb.CAMBparams()
    p.set_cosmology(**{k: v for k, v in PLANCK18.items() if k not in ('As', 'ns')})
    p.InitPower.set_params(As=PLANCK18['As'], ns=PLANCK18['ns'])
    p.Want_CMB = False
    p.set_for_lmax(lmax, lens_potential_accuracy=0, nonlinear=False)
    p.set_matter_power(redshifts=[ze, 0.], kmax=2.)
    p.SourceWindows = [camb.sources.SplinedSourceWindow(z=z, W=w, bias=b, source_type='counts')]
    for termo in ('redshift', 'velocity', 'timedelay', 'ISW', 'potential', 'lensing'):
        setattr(p.SourceTerms, 'counts_' + termo, False)
    r = camb.get_results(p)
    cl = r.get_source_cls_dict(lmax=lmax, raw_cl=True)['W1xW1'].copy()
    if not np.all(np.isfinite(cl[2:]) & (cl[2:] > 0)) or cl[-1] < 1e-6 * cl.max():
        raise ValueError("Projeção instável no CAMB. Confira a amostragem de n(z)")
    k = (ell + .5) / r.comoving_radial_distance(ze)
    tr = r.get_matter_transfer_data()
    t = tr.transfer_z('delta_tot', 0)
    tk = np.interp(k, tr.q, t/t[0])
    d, d0 = r.get_sigma8()
    db = 3*fnl*(b-1)*1.686*p.omegam*(p.H0/299792.458)**2 / (k*k*tk*(d/d0))
    cl *= (1 + db/b)**2
    x = np.sqrt(ell*(ell+1)*hp.nside2pixarea(nside)/np.pi)
    janela = np.ones_like(x)
    janela[1:] = 2*j1(x[1:])/x[1:]
    return dict(cl_camb=cl, cl_pix=cl*janela**2, delta_b=db, janela=janela, z_medio=ze)


def espectro_gaussiano(cl):
    """Inverte xi_LN = exp(xi_G)-1 por quadratura de Gauss-Legendre.

    Banda finita e positividade impedem a inversão exata (em particular
    no monopolo e dipolo). Retorna também o espectro previsto após o corte.
    """
    x, w = roots_legendre(2*len(cl))
    p = legvander(x, len(cl)-1)
    fator = (2*np.arange(len(cl))+1)/(4*np.pi)
    xi = p @ (cl*fator)
    if xi.min() <= -1:
        raise ValueError("Correlação incompatível com campo lognormal")
    cg = np.maximum(0., 2*np.pi * (p.T @ (w*np.log1p(xi))))
    cg[:2] = 0.
    recuperado = 2*np.pi * (p.T @ (w*np.expm1(p @ (cg*fator))))
    return cg, recuperado


def campo_lognormal(hpix, nside, cl_gauss, rng):
    """Sorteia a_lm de um campo real sem mudar o RNG global."""
    lmax = len(cl_gauss)-1
    alm = rng.standard_normal(hp.Alm.getsize(lmax)) + 1j*rng.standard_normal(hp.Alm.getsize(lmax))
    alm[:lmax+1] = np.sqrt(2)*alm[:lmax+1].real  # m=0
    hp.almxfl(alm, np.sqrt(cl_gauss/2), inplace=True)
    g = hp.alm2map(alm, nside, pol=False)[hpix]
    var = np.dot(2*np.arange(lmax+1)+1, cl_gauss)/(4*np.pi)
    return np.expm1(g - var/2)


def norte_dr9(hpix, nside=256):
    """BASS/MzLS pelo centro do pixel e pela resolução de sobreposição DR9."""
    ra, dec = hp.pix2ang(nside, hpix, lonlat=True)
    _, lat = hp.Rotator(coord=['C', 'G'])(ra, dec, lonlat=True)
    return (dec > 32.375) & (lat > 0)


def mapas_estelares(hpix, nside, gaia):
    """Mapa Gaia RING de céu inteiro. Suaviza em céu cheio antes do corte."""
    estrelas = hp.ud_grade(np.asarray(gaia, float), nside)
    halo = hp.smoothing(estrelas, sigma=np.deg2rad(1.), iter=0, pol=False)
    return estrelas[hpix], halo[hpix]


def contaminacoes(n, fpix, s, profundidade, seeing, ebv, estrelas, halo, norte):
    """Retorna F de média unitária em área e coeficientes do ajuste linear.

    Profundidade em mag (maior = mais fundo). Amplitudes sintéticas, salvo
    ajuste linear. F_aditiva é a razão das médias em delta=0. A intensidade
    para delta != 0 é calculada separadamente em simular().
    """
    def media(a):
        return np.average(a, weights=fpix, axis=0)

    def padronizar(a):
        x = np.asarray(a, float) - media(a)
        sigma = np.sqrt(media(x*x))
        return x / np.where(sigma > 0, sigma, 1.)

    if np.any(fpix <= 0) or np.any(estrelas < 0) or not np.isfinite(s).all():
        raise ValueError("Verifique máscara, estrelas e mapas")
    t = n / (fpix*(n.sum()/fpix.sum()))
    x = padronizar(s)
    raiz = np.sqrt(fpix)
    beta = np.linalg.lstsq(raiz[:, None]*x, raiz*(t-1), rcond=None)[0]
    prof, psf, poeira, h = [np.clip(padronizar(a), -4, 4)
                            for a in (profundidade, seeing, ebv, halo)]
    f = {
        'linear': np.maximum(0.05, 1 + x @ beta),
        'nao_linear': (.85 + .15*expit(3*(prof+.5))) * np.exp(-.04*poeira + .025*psf*prof),
        'nao_local': np.exp(-.06*h),
        'degrau': 1. + .06*np.asarray(norte, float),
        'aditiva': 1. - FRACAO_ESPURIA + FRACAO_ESPURIA*estrelas/media(estrelas),
    }
    for nome, a in f.items():
        if not np.all(np.isfinite(a) & (a > 0)):
            raise ValueError(f"F inválido em {nome}")
        f[nome] = a / media(a)
    return f, beta


def simular(hpix, fpix, nside, nbar, cl_gauss, fatores, semente):
    """Pareia por desbaste e superposição de Poisson, preservando marginais.

    Cada família parte da mesma contagem limpa. Na aditiva substituímos
    uma fração média das galáxias por estrelas independentes de delta.
    nbar em objetos por pixel de cobertura integral.
    """
    fluxos = np.random.SeedSequence(semente).spawn(2 + len(fatores))
    delta = campo_lognormal(hpix, nside, cl_gauss, np.random.default_rng(fluxos[0]))
    base = nbar * fpix
    taxa = base * (1 + delta)
    limpo = np.random.default_rng(fluxos[1]).poisson(taxa)
    saida = dict(n_limpo=limpo.astype('i4'), delta=delta.astype('f4'))
    for fluxo, nome in zip(fluxos[2:], sorted(fatores)):
        rng = np.random.default_rng(fluxo)
        f = fatores[nome]
        if nome == 'aditiva':
            prob = 1 - FRACAO_ESPURIA
            extra = base * np.maximum(f - prob, 0.)
        else:
            prob = np.minimum(f, 1.)
            extra = taxa * np.maximum(f - 1., 0.)
        contagem = rng.binomial(limpo, prob) + rng.poisson(extra)
        saida['n_'+nome] = contagem.astype('i4')
        saida['F_'+nome] = f.astype('f4')
    return saida
