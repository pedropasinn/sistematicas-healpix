"""Atributos DECam e validação espacial no Sul, bin 1 de Main LRG."""
from pathlib import Path

import healpy as hp
import numpy as np
import pandas as pd

from src import dobras, espectro, metodos
from src.dados import carregar_tabela

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "saidas/exposicoes"
MOCKS = ROOT / "saidas/mocks/bin1"
OUT = ROOT / "saidas/c3"
BORDAS = [2, 10, 20, 50, 80, 130, 200, 300]


def dispersao_ar(hpix, pasta=EXP):
    """Usa o primeiro CCD de cada exposição, como em exposicoes.resumir."""
    with np.load(pasta/"csr.npz") as a:
        np.testing.assert_array_equal(hpix, a["hpix"])
        ptr, idx = a["ptr"], a["idx"]
    tab = np.load(pasta/"ccds.npy", mmap_mode="r")
    px = np.repeat(np.arange(len(hpix), dtype="i4"), np.diff(ptr))
    exp = tab["expnum"][idx]
    unico = np.r_[True, (px[1:] != px[:-1]) | (exp[1:] != exp[:-1])]
    ok = unico & (tab["ccd_cuts"][idx] == 0)
    p, j = px[ok], idx[ok]
    dados = {}
    for b in "grz":
        m = tab["banda"][j] == b.encode()
        v = tab["airmass"][j[m]].astype(float)
        desvios = pd.Series(v).groupby(p[m], sort=False).std(ddof=0)
        dados["sigma_ar_"+b] = desvios.reindex(range(len(hpix))).to_numpy()
    return dados


def carregar():
    t = carregar_tabela(bin=1)
    h = t["hpix"]
    with np.load(MOCKS/"geometria.npz") as g:
        for k in ("hpix", "fpix", "regiao"):
            np.testing.assert_array_equal(t[k], g[k])
    with np.load(EXP/"resumos.npz") as a:
        np.testing.assert_array_equal(h, a["hpix"])
        extras = {k:a[k] for k in a.files if k != "hpix" and not k.startswith("n_exp_")}
    extras.update(dispersao_ar(h))
    s = np.column_stack([t["s"], *extras.values()])
    sul = t["regiao"] != "norte"
    mask = sul & np.isfinite(s).all(axis=1)
    nomes = [*t["nomes"], *extras]
    f = t["fpix"][mask]
    hpix, r, x = h[mask], t["regiao"][mask], s[mask]
    d = dobras.blocos(hpix, 8, 5, 42, profundidade=x[:, nomes.index("GALDEPTH_Z")], ebv=x[:, 0])
    return dict(h=hpix, regiao=r, x=x, nomes=nomes, f=f, d=d, mask=mask,
                n=t["n"][mask], n_sul=int(sul.sum()), area_sul=t["fpix"][sul].sum()*t["area_pix_deg2"],
                area=f.sum()*t["area_pix_deg2"], pai=hp.ring2nest(256, hpix)//1024)


def particoes(t, modo):
    """O teste regional fica inteiramente fora do ajuste e da parada antecipada."""
    d = t["d"]
    if modo == "b8":
        for k in range(5):
            teste = d == k
            val = d == (k+1) % 5
            yield ~(teste | val), val, teste
    elif modo == "transferencia":
        for destino in ("decals", "des"):
            teste = t["regiao"] == destino
            val = ~teste & (d == 0)
            yield ~teste & ~val, val, teste
    else:
        raise ValueError(modo)


def ajustar(t, n, modo, metodo, p):
    x, f = t["x"][:, :p], t["f"]
    pred = np.full(len(f), np.nan)
    for tr, va, te in particoes(t, modo):
        modelo = metodos.METODOS[metodo](
            n=n[tr], fpix=f[tr], s=x[tr], n_val=n[va], fpix_val=f[va], s_val=x[va],
            semente=0, num_threads=1)
        pred[te] = modelo(x[te])
    assert (pred > 0).all() and np.isfinite(pred).all()
    return metodos.normalizar(pred, f)


def grupos(x, f):
    """Mesmas bordas de espectro.chi2_densidade, sem bins vazios por empates."""
    grupos = []
    for a in x.T:
        q = np.quantile(a, np.linspace(.005, .995, 9))
        _, g = np.unique(np.searchsorted(q[1:-1], a, side="right"), return_inverse=True)
        grupos.append((g.astype(np.int32), np.bincount(g, f)))
    return grupos


def chi_mapas(n, f, w, bins):
    y = n*w
    media = y.sum()/f.sum()
    for g, area in bins:
        rel = np.bincount(g, y)/(area*media)
        cnt = np.bincount(g, n)
        assert np.all(cnt > 0)
        yield len(area), float(np.sum(cnt*((rel-1)/rel)**2))


def bandas(cl):
    return espectro.binar(cl, BORDAS)[1]


def avaliar(t, i, regiao, bins, n, delta, modelos):
    """Estatísticas na própria região de teste, inclusive sua normalização."""
    mask = np.ones(len(n), bool) if regiao == "sul" else t["regiao"] == regiao
    h, f, n = t["h"][mask], t["f"][mask], n[mask]
    fsky = (f@f)/hp.nside2npix(256)
    def alm(d):
        return hp.map2alm(espectro.mapa_cheio(256, h, f*d), lmax=300, pol=False)
    if delta is not None:
        a = delta[mask]
        v = alm((1+a)/(1+np.average(a, weights=f))-1)
        verdade = bandas(hp.alm2cl(v)/fsky)
    else:
        verdade = np.full(len(BORDAS)-1, np.nan)
    cls, chi, perdas = [], [], []
    _, pais = np.unique(t["pai"][mask], return_inverse=True)
    for nome, pred in modelos.items():
        info = dict(i=i, destino=regiao, modelo=nome)
        p = metodos.normalizar(pred[mask], f)
        w = 1/p
        for k, (num, c) in enumerate(chi_mapas(n, f, w, bins)):
            chi.append(dict(**info, mapa=t["nomes"][k], grupo="base" if k < 16 else "extras",
                            bins=num, chi2=c))
        d = alm(espectro.sobredensidade(n, f, w))
        auto = bandas(hp.alm2cl(d)/fsky-espectro.ruido_poisson(n, f, 256, w))
        cross = bandas(hp.alm2cl(d, v)/fsky) if delta is not None else verdade
        for l, x, c, a in zip(BORDAS, auto, cross, verdade):
            cls.append(dict(**info, ell=l, auto=x, cross=c, verdade=a))
        # Ganho do log-score de Poisson sobre o uniforme, perfilando a média.
        ganho = n*np.log(p)-(n.sum()/f.sum())*f*(p-1)
        for j, (g, area) in enumerate(zip(np.bincount(pais, ganho), np.bincount(pais, f))):
            perdas.append(dict(**info, bloco=j, log_ganho=g, area=area))
    return cls, chi, perdas


def executar(t, i, cortes, metodos_fit):
    if i < 0:
        n, delta = t["n"], None
    else:
        with np.load(MOCKS/f"mock_{i:04d}.npz") as m:
            n, delta = m["n_limpo"][t["mask"]], m["delta"][t["mask"]].astype(float)
    res = [[], [], []]
    for modo in ("b8", "transferencia"):
        modelos = dict(bruto=np.ones(len(n)))
        for metodo in metodos_fit:
            for p in (16, len(t["nomes"])):
                modelos[f"{metodo}_{p}"] = ajustar(t, n, modo, metodo, p)
        if i < 0:
            np.savez_compressed(OUT/f"F_{modo}.npz", hpix=t["h"], **modelos)
        for regiao in (["sul"] if modo == "b8" else ["decals", "des"]):
            linhas = avaliar(t, i, regiao, cortes[regiao], n, delta, modelos)
            for buf, lote in zip(res, linhas):
                buf.extend(lote)
    return tuple(pd.DataFrame(r) for r in res)


def base_gam(x, treino):
    """Splines lineares de caudas constantes. Nós calculados só no treino."""
    from scipy.sparse import csr_matrix, block_diag
    indices = [np.zeros(len(x), dtype=np.int32)]
    valores = [np.ones(len(x))]
    penal = [np.zeros((1, 1))]
    inicio = 1
    for v in x.T:
        nos = np.unique(np.quantile(v[treino], [.01, .1, .3, .5, .7, .9, .99]))
        if len(nos) < 2:
            continue
        j = np.searchsorted(nos, v).clip(1, len(nos)-1)
        r = np.clip((v-nos[j-1])/(nos[j]-nos[j-1]), 0, 1)
        indices.extend([(inicio+j-1).astype("i4"), (inicio+j).astype("i4")])
        valores.extend([1-r, r])
        eye = np.eye(len(nos))
        diff = np.diff(eye, axis=0)
        penal.append(500*diff.T@diff+50*eye)
        inicio += len(nos)
    ptr = np.arange(len(x)+1, dtype="i4")*len(indices)
    B = csr_matrix((np.column_stack(valores).ravel(), np.column_stack(indices).ravel(), ptr),
                   shape=(len(x), inicio))
    B.eliminate_zeros()
    return B, block_diag(penal).toarray()


def gam_lote(t, n, modo, p):
    """GAM de Poisson penalizado. Uma coluna por céu, sem partilha de contagens.

    Iterações com curvatura fixa na intensidade de referência. Cada passo
    resolve o sistema pequeno pré-condicionado pelo Gram da base no treino.
    """
    from scipy.linalg import cho_factor, cho_solve
    pred = np.full(n.shape, np.nan)
    for tr, _, te in particoes(t, modo):
        B, penal = base_gam(t["x"][:, :p], tr)
        Z, X = B[te], B[tr]
        del B
        f, y = t["f"][tr, None], n[tr]
        e = f*(y.sum(0)/f.sum())
        # Mesmo precondicionador em cada coluna. O gradiente usa a taxa de cada céu.
        denso = X.toarray()
        denso *= np.sqrt(f*4.31)
        chol = cho_factor(denso.T@denso+penal)
        del denso
        beta = np.zeros((X.shape[1], y.shape[1]))
        for _ in range(40):
            grad = X.T@(y-e*np.exp(X@beta))-penal@beta
            passo = cho_solve(chol, grad)
            beta += passo
            if np.max(np.abs(passo)) < 1e-6:
                break
        else:
            raise ValueError("GAM sem convergência")
        pred[te] = np.exp(Z@beta)
        del X, Z
    assert np.isfinite(pred).all()
    return pred/np.average(pred, weights=t["f"], axis=0)
