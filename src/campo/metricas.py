"""Integração condicional e diagnóstico entre céus pareados."""
import numpy as np
from scipy.stats import binomtest

from .dados import OUT, FAMILIAS, MOCKS
from .posterior import Modelo


def integrar(m, escala_media, p, passo=.00025):
    """Mistura das condicionais exatas de a|y por quadratura unidimensional.

    'escala_media' registra (q-r)/(2*(alpha-1)), o suficiente para recuperar q.
    Integramos todos os estados pós-aquecimento, inclusive rejeições.
    """
    q = escala_media*(m.alpha-1)+.5*m.r
    baixo = max(.25, escala_media.min()-.15)
    alto = min(4., escala_media.max()+.15)
    grid = np.arange(baixo, alto+passo, passo)
    lp = -(m.alpha+1)*np.log(grid)-.5*m.r*grid-q[:, None]/grid
    w = np.exp(lp-lp.max(axis=1)[:, None])
    w /= w.sum(axis=1)[:, None]
    pdf = w.mean(axis=0)
    assert pdf[[0, -1]].max() < 1.e-10
    a = m.amplitude(grid)
    lo, hi = np.interp([.16,.84], np.cumsum(pdf)-.5*pdf, a)
    mu = pdf@a
    var = pdf@(a-mu)**2
    s = w@a
    cov = np.mean((p-p.mean())*(s-mu))
    corr = cov/np.sqrt(var)/p.std() if p.std()>0 else np.nan
    lotes = np.array_split(s, 8)
    ep = np.std([v.mean() for v in lotes], ddof=1)/np.sqrt(8)
    return dict(A=mu, lo=lo, hi=hi, largura=(hi-lo)/2, cobre=int(lo<=1<=hi),
                a_log=pdf@grid, corr=corr, dp_A=np.sqrt(var), cov=cov, ep_mc=ep)


def individuais(nome, ns, modelo, mapas=True):
    """A verdade entra apenas aqui, depois de concluída a inferência."""
    m = Modelo(ns, modelo)
    pasta = OUT/nome/f'ns{ns}'/modelo
    linhas = []
    if mapas:
        with np.load(OUT/f'ns{ns}'/'dados.npz') as arq:
            inv = arq['inv']
        with np.load(MOCKS/'geometria.npz') as arq:
            fp = arq['fpix']
        area = np.bincount(inv, fp)
        def reduzir(x):
            return np.bincount(inv, fp*x)/area
    for fam in FAMILIAS:
        for arq in sorted(pasta.glob(f'{fam}_??_??.npz')):
            with np.load(arq) as r:
                tr = r['tr'][int(r['aquecer']):]
                ids = r['ids']
                b0 = r['b'][:, 0]
                if mapas:
                    estimados = r['mapas'].astype(float)
            for j, i in enumerate(ids):
                a, p, escala, ay, ap, aa, ratio = tr[:, :7, j].T
                # Os limites de a e do intercepto são largos. Confirma que
                # a integral gaussiana sem truncamento é precisa no suporte.
                zmin = np.min((1-abs(b0[:, j]))/np.sqrt(a*m.cov_b[0, 0]))
                if zmin < 10 or a.min() <= .25 or a.max() >= 4:
                    raise ValueError('Limites do prior ativos')
                l = integrar(m, escala, p)
                qlo, qhi = np.quantile(m.amplitude(a), [.16, .84])
                l.update(nome=nome, ns=ns, modelo=modelo, familia=fam, i=int(i),
                         p=p.mean(), sd_p=p.std(), p_zero=(p==0).mean(), zmin=zmin,
                         aceite_y=ay.mean(), aceite_p=ap.mean(), aceite_a=aa.mean(),
                         A_bruto=m.amplitude(a).mean(), cobre_bruto=int(qlo<=1<=qhi),
                         n=len(a), max_erro_h=np.max(abs(ratio)))
                if mapas:
                    delta, resp, intr = estimados[:, :, j]
                    with np.load(MOCKS/f'mock_{i:04d}.npz') as mock:
                        verdade = reduzir(mock['delta'])
                        f = reduzir(mock['F_nao_linear']) if fam=='nao_linear' else 1.
                    l['r_delta'] = np.corrcoef(delta, verdade)[0, 1]
                    l['erro_delta'] = np.sqrt(m.area@(delta-verdade)**2)
                    l['erro_F'] = np.sqrt(m.area@(resp/(m.area@resp)-f)**2)
                    l['p_efetivo'] = m.area@intr/(m.area@(intr+resp))
                    l['A_latente'] = m.amplitude(np.mean((m.D@(np.log1p(verdade)+m.v0))**2))
                linhas.append(l)
    return linhas


def resumo(df):
    """EP entre céus, intervalo binomial exato e bootstrap pareado das larguras."""
    out = []
    for ns, lote in df.groupby('ns'):
        ref = lote[(lote.modelo=='referencia') & (lote.nome=='principal')].set_index('i')
        if not len(ref):
            continue
        for (nome, mod, fam), t in lote.groupby(['nome','modelo','familia']):
            t = t.set_index('i').sort_index()
            ix = ref.index.intersection(t.index)
            if len(ix) < 2:
                continue
            t, r = t.loc[ix], ref.loc[ix]
            sig = r.A.std()
            n = len(t)
            w = t.largura.mean()/r.largura.mean()
            low, high = binomtest(int(t.cobre.sum()), n).proportion_ci()
            dif = t.A-r.A
            vi = (t.A.mean()-1)/sig
            bo = np.random.default_rng(7511).integers(n, size=(5000, n))
            def boot(x):
                return np.asarray(x)[bo].mean(axis=1)
            wlo, whi = np.quantile(boot(t.largura)/boot(r.largura), [.025,.975])
            passa = abs(vi)<.2 and .55<=t.cobre.mean()<=.80 and w<1.20
            out.append(dict(ns=ns, nome=nome, modelo=mod, familia=fam, ceus=n, sigma_ref=sig,
                A=t.A.mean(), vies_sigma=vi, ep_sigma=t.A.sem()/sig, dispersao=t.A.std(),
                desloc=dif.mean(), ep_dif=dif.sem(), largura=t.largura.mean(), custo=w,
                wlo=wlo, whi=whi, cobertura=t.cobre.mean(), c_inf=low, c_sup=high,
                cobre_bruto=t.cobre_bruto.mean(), A_bruto=t.A_bruto.mean(), a_log=t.a_log.mean(),
                p=t.p.mean(), p_zero=t.p_zero.mean(), sd_p=t.sd_p.mean(), disp_p=t.p.std(),
                p_efetivo=t.p_efetivo.mean(), corr=t['corr'].mean(), aceite=t.aceite_y.mean(),
                ep_mc=np.linalg.norm(t.ep_mc)/n, r_delta=t.r_delta.mean(),
                erro_F=t.erro_F.mean(), erro_delta=t.erro_delta.mean(), A_latente=t.A_latente.mean(),
                passa=passa))
    return out
