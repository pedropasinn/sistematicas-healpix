"""Mistura da cadeia, largura mínima e projeção de uma calibração externa."""
from c4_rodar import OUT
import numpy as np
import pandas as pd


def ess(x):
    # Soma inicial positiva de pares de autocovariâncias. Estimativa de uma
    # única cadeia, não demonstra convergência entre inicializações.
    x = x-x.mean()
    if x@x <= 1.e-24:
        return np.nan
    ac = np.correlate(x, x, mode='full')[len(x)-1:]/(x@x)
    pares = ac[:len(ac)//2*2].reshape(-1,2).sum(axis=1)
    negativos = np.flatnonzero(pares <= 0)
    fim = negativos[0] if len(negativos) else len(pares)
    return len(x)/max(1., 2.*pares[:fim].sum()-1.)


def diagnosticar(t):
    saida = []
    for (ns,nome,modelo,fam), g in t.groupby(['ns','nome','modelo','familia']):
        raiz = OUT/nome/f'ns{ns}'/modelo
        tracos = []
        for f in sorted(raiz.glob(f'{fam}_??_??.npz')):
            with np.load(f) as arq:
                tracos.append(arq['tr'][int(arq['aquecer']):])
        tr = np.concatenate(tracos, axis=-1)
        a = tr[:, 0]
        p = tr[:, 1]
        aa = np.array([ess(c) for c in a.T])
        pp = np.array([ess(c) for c in p.T])
        # p é o coeficiente de G em unidades da densidade fiducial.
        # Verdade somente para aferição após o ajuste.
        alvo = .03 if fam == 'aditiva' else 0.
        lo, hi = np.quantile(p, [.16, .84], axis=0)
        cobre = np.mean((lo <= alvo) & (alvo <= hi))
        dif = (a[:len(a)//2].mean(axis=0)-a[len(a)//2:].mean(axis=0))
        saida.append(dict(ns=ns,nome=nome,modelo=modelo,familia=fam,ceus=len(g),
                          ess_a_med=np.median(aa),ess_a_min=aa.min(),
                          ess_p_med=np.nanmedian(pp) if np.isfinite(pp).any() else np.nan,
                          cob_p=cobre, largura_p=np.mean(hi-lo)/2,
                          delta_metades=dif.mean(),ep_metades=dif.std(ddof=1)/np.sqrt(len(g)),
                          erro_medio_mc=np.linalg.norm(g.ep_mc)/len(g),zmin=g.zmin.min(),
                          a_min=a.min(),a_max=a.max(),aceite_p=g.aceite_p.mean(),
                          aceite_y=g.aceite_y.mean(),aceite_a=g.aceite_a.mean()))
    return pd.DataFrame(saida)


def calibracao(t):
    """Previsão local gaussiana de largura. Nenhum dado externo foi usado."""
    saida = []
    for (ns,nome,modelo), g in t[t.familia=='aditiva'].groupby(['ns','nome','modelo']):
        ref = t[(t.ns==ns)&(t.modelo=='referencia')&t.i.isin(g.i)]
        for erro in [np.inf,.01,.005,.003,.002,.001,0.]:
            v = g.sd_p**2+erro**2
            # Equivalente gaussiano de uma medida externa independente de p.
            sd = np.sqrt(np.maximum(0.,g.dp_A**2-g['cov']**2/v))
            rel = sd.mean()/ref.dp_A.mean()
            saida.append(dict(ns=ns,nome=nome,modelo=modelo,sigma_ext=erro,largura_sd=rel,
                              resposta_p=(g['cov']/v).mean(),
                              n_rotulos=.97*.03/erro**2 if erro>0 else np.inf))
    return pd.DataFrame(saida)


if __name__=='__main__':
    t = pd.read_csv(OUT/'ceus.csv')
    for nome, func in [('mistura',diagnosticar),('calibracao',calibracao)]:
        r = func(t)
        print(r.to_string(index=False))
        r.to_csv(OUT/f'{nome}.csv', index=False)
