"""Método L no bin 1. Área em graus quadrados e fotometria em mag AB."""
from pathlib import Path
import numpy as np
import healpy as hp
import fitsio

from src.dados import LRG, carregar_tabela

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"saidas/c3"
CAT = LRG/"catalogs"
NZ = LRG/"redshift_dist/main_lrg_pz_dndz_iron_v0.4_dz_0.02.txt"
ARQUIVOS = {"dr9_lrg_pzbins.fits": 545264640, "more/dr9_lrg_pz.fits": 532872000,
            "more/dr9_lrg_photom.fits": 1524251520}
MAPAS = ["GALDEPTH_Z", "PSFSIZE_Z", "EBV", "GALDEPTH_G", "GALDEPTH_R", "PSFSIZE_G", "PSFSIZE_R"]
VISITAS = ["seeing_q10_r", "seeing_q10_z"]
CAMPOS = ["photoz", "sigma_photoz", "g", "r", "z", "w1", "g-r", "r-z", "z-w1"]


def arquivo(nome):
    for p in (CAT/nome, OUT/"cache"/Path(nome).name):
        if p.exists() and p.stat().st_size == ARQUIVOS[nome]:
            return p
    raise FileNotFoundError("FITS ausente ou incompleto: "+nome)


def ler_catalogo(t):
    """Lê arquivos alinhados do DESI em lotes e reconcilia o mapa por pixel."""
    pos = np.full(hp.nside2npix(256), -1)
    pos[t["hpix"]] = np.arange(len(t["hpix"]))
    nomes = list(ARQUIVOS)
    paths = [arquivo(k) for k in nomes]
    partes = []
    with fitsio.FITS(paths[0]) as base, fitsio.FITS(paths[1]) as pz, fitsio.FITS(paths[2]) as fot:
        n = base[1].get_nrows()
        assert n == fot[1].get_nrows() == pz[1].get_nrows()
        for ini in range(0, n, 400000):
            j = slice(ini, min(ini+400000, n))
            a = base[1][j]
            sel = (a["pz_bin"] == 1) & (a["lrg_mask"] == 0)
            for b in "GRZ":
                sel &= a["PIXEL_NOBS_"+b] >= 2
            a = a[sel]
            pix = pos[hp.ang2pix(256, a["RA"], a["DEC"], lonlat=True)]
            m = pix >= 0
            a = a[m]
            z, f = pz[1][j][sel][m], fot[1][j][sel][m]
            np.testing.assert_array_equal(z["Z_PHOT_MEDIAN"], a["Z_PHOT_MEDIAN"])
            np.testing.assert_array_equal(f["EBV"], a["EBV"])
            bloco = dict(pix=pix[m], photoz=a["Z_PHOT_MEDIAN"].astype(float),
                         sigma_photoz=z["Z_PHOT_STD"].astype(float),
                         spec=z["Z_SPEC"].astype(float), treino=z["TRAINING"].astype(bool))
            for b in ("G", "R", "Z", "W1"):
                bloco[b.lower()] = magnitude(f["FLUX_"+b], f["MW_TRANSMISSION_"+b])
            partes.append(bloco)
    dados = {k:np.concatenate([v[k] for v in partes]) for k in partes[0]}
    np.testing.assert_array_equal(np.bincount(dados["pix"], minlength=len(t["hpix"])), t["n"])
    for b1,b2 in (("g","r"),("r","z"),("z","w1")):
        dados[b1+"-"+b2] = dados[b1]-dados[b2]
    return dados


def magnitude(fluxo, transmissao):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((fluxo > 0)&(transmissao > 0),
                        22.5-2.5*np.log10(fluxo.astype(float)/transmissao), np.nan)


def pixelizacao():
    t = carregar_tabela(bin=1)
    x = {k:t["s"][:,t["nomes"].index(k)] for k in MAPAS}
    with np.load(OUT/"atributos.npz") as g:
        idx = np.full(hp.nside2npix(256), -1)
        idx[t["hpix"]] = np.arange(len(t["hpix"]))
        j = idx[g["hpix"]]
        assert np.all(j >= 0)
        s = g["x"]
        np.testing.assert_array_equal(s[:,:16], t["s"][j])
        for k in VISITAS:
            x[k] = np.full(len(t["hpix"]), np.nan)
            x[k][j] = s[:, list(g["nomes"]).index(k)]
    t.update(x=x, area=t["fpix"]*t["area_pix_deg2"], pai=hp.ring2nest(256,t["hpix"])//1024)
    return t


def quintis(x, area):
    """Determina limites usando área observada. Empates vão para o mesmo grupo."""
    j = np.argsort(x)
    a = np.cumsum(area[j])
    bordas = x[j[np.searchsorted(a, np.arange(1,5)*a[-1]/5)]]
    return np.searchsorted(bordas, x, side="right"), bordas


def ep_jack(x):
    return np.sqrt(len(x)-1)*np.std(x, axis=0)


def excluir(x):
    return x.sum(axis=0)-x


def matriz(bloco, grupo, valor=None, k=5):
    return np.bincount(k*bloco+grupo, weights=valor, minlength=k*(bloco.max()+1)).reshape(-1,k)


def distribuicoes(y, pai, q, nblocos, sinais):
    """KS exato nos extremos e teste auxiliar na grade por multiplicadores espaciais."""
    from scipy.stats import ks_2samp
    ok = np.isfinite(y)
    v, b, g = y[ok], pai[ok], q[ok]
    def somas(w=None):
        return np.bincount(5*b+g, weights=w, minlength=nblocos*5).reshape(-1, 5)
    cont, soma = somas(), somas(v)
    medias = soma.sum(0)/cont.sum(0)
    leave = excluir(soma)/excluir(cont)
    stats = []
    for j in range(5):
        conjunto = v[g == j]
        p = np.percentile(conjunto, [10, 50, 90])
        stats.append(dict(q=j+1, n=len(conjunto), media=medias[j], ep=ep_jack(leave[:, j]),
                          p10=p[0], mediana=p[1], p90=p[2]))
    baixo, alto = v[g == 0], v[g == 4]
    ks = ks_2samp(baixo, alto, method="asymp").statistic
    # A grade é definida pela distribuição conjunta, sem usar as diferenças.
    limites = np.unique(np.quantile(v, np.arange(1, 101)/101))
    k = len(limites)+1
    def cdf(j):
        m = g == j
        indices = np.searchsorted(limites, v[m], side="left")
        freq = np.bincount(b[m]*k+indices, minlength=k*nblocos).reshape(nblocos, k)
        acumulada = np.cumsum(freq, axis=1)[:, :-1]
        f = acumulada.sum(0)/m.sum()
        return f, (acumulada-cont[:, j, None]*f)/m.sum()
    f1, s1 = cdf(0)
    f5, s5 = cdf(4)
    d = np.max(np.abs(f5-f1))
    sim = np.max(np.abs(sinais@(s5-s1)), axis=1)
    p = (1+(sim >= d).sum())/(1+len(sim))
    dif = dict(delta=medias[4]-medias[0], ep=ep_jack(leave[:,4]-leave[:,0]), ks=ks,
               ks_grade=d, p_bloco=p, n1=len(baixo), n5=len(alto))
    return stats, dif


def decompor(n, brilhantes, area):
    """Contraste Q5-Q1. O traçador de referência é a metade mais brilhante em z."""
    def calcular(c, h, a):
        rho = c/a
        frac = h/c
        total = np.log(rho[...,4]/rho[...,0])
        mix = np.log(frac[...,0]/frac[...,4])
        return dict(log_dens=total, log_brilho=total-mix, log_mix=mix,
                    delta_frac_fra=frac[...,0]-frac[...,4],
                    delta_rho=rho[...,4]-rho[...,0],
                    delta_rho_fracas=((c[...,4]-h[...,4])/a[...,4]-(c[...,0]-h[...,0])/a[...,0]))
    v = calcular(n.sum(0), brilhantes.sum(0), area.sum(0))
    leave = calcular(excluir(n), excluir(brilhantes), excluir(area))
    v.update({"ep_"+k:ep_jack(x) for k,x in leave.items()})
    return v


def kernel_limber(z, ells=(50, 100, 200)):
    """Densidade linear, viés constante e unidades com k em 1/Mpc."""
    import camb
    from src.mocks import PLANCK18
    p = camb.CAMBparams()
    p.set_cosmology(**{k:v for k,v in PLANCK18.items() if k not in ("As", "ns")})
    p.InitPower.set_params(As=PLANCK18["As"], ns=PLANCK18["ns"])
    p.Want_CMB = False
    p.WantCls = False
    p.DoLensing = False
    p.set_matter_power(redshifts=z[::-1], kmax=5.)
    r = camb.get_results(p)
    pk = r.get_matter_power_interpolator(nonlinear=False, hubble_units=False, k_hunit=False)
    chi = r.comoving_radial_distance(z)
    kernel = np.array([r.hubble_parameter(z)/299792.458/chi**2*
                       pk.P(z, (l+.5)/chi, grid=False) for l in ells])
    return kernel


def calibrar(c, z, alvo, dispersao=True):
    """P(z verdadeiro | célula) via espectroscopia e ajuste das margens por IPF."""
    from scipy.ndimage import gaussian_filter1d
    cel = np.searchsorted(np.linspace(.4, .545, 13)[1:-1], c["photoz"])
    if dispersao:
        cel = cel*3+np.searchsorted(np.quantile(c["sigma_photoz"], [1/3,2/3]), c["sigma_photoz"])
    spec = c["spec"]
    ok = (spec > 0) & (spec < z[-1]+.01) & ~c["treino"]
    b = np.searchsorted((z[1:]+z[:-1])/2, spec[ok])
    freq = matriz(cel[ok], b, k=len(z))
    w = np.bincount(cel)/len(cel)
    assert len(freq) == len(w) and (freq.sum(1)>0).all()
    a = gaussian_filter1d(freq, .7, axis=1)+.01
    alvo = alvo/alvo.sum()
    for _ in range(500):
        a *= np.divide(alvo, a.sum(0), out=np.zeros_like(alvo), where=alvo > 0)
        a *= (w/a.sum(1))[:, None]
        if abs(a.sum(0)-alvo).max() < 1e-10:
            break
    np.testing.assert_allclose(a.sum(0), alvo, atol=1e-9)
    return cel, a/w[:, None], int(ok.sum()), int(freq.sum(1).min())


def impacto(cel, cond, pai, q, area, z, kernel, pesos_obj=None):
    """Projeções locais e média de áreas no limite de regiões grandes."""
    ncel = cond.shape[0]
    freq = np.bincount((pai*5+q)*ncel+cel, weights=pesos_obj,
                       minlength=area.size*ncel).reshape(*area.shape,ncel)
    hist = np.einsum("ijk,kl->ijl", freq, cond)
    def medir(h, a):
        p = h/h.sum(-1, keepdims=True)
        pesos = a/a.sum(-1, keepdims=True)
        ref = np.sum(p*pesos[...,None], axis=-2)
        pot = (p**2)@kernel.T
        hom = (ref**2)@kernel.T
        local = pot/hom[...,None,:]-1
        return dict(delta_cl=pot[...,4,:]/pot[...,0,:]-1,
                    mistura=(pesos[...,None]*local).sum(axis=-2),
                    dz=(p[...,4,:]-p[...,0,:])@z), local, p
    v, local, p = medir(hist.sum(0), area.sum(0))
    leave, _, _ = medir(excluir(hist), excluir(area))
    v.update({"ep_"+k:ep_jack(x) for k,x in leave.items()})
    return v, local, p
