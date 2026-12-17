"""Conferências independentes da seleção, momentos, cadeias e critérios."""
from c8_ambiente import ROOT, OUT, CACHE
import ast
import re
import numpy as np
import pandas as pd
from src.campo.momentos_multi import Momentos
from c8_pureza import estimar


def metodos():
    rng=np.random.default_rng(821)
    n=600
    x=np.c_[np.ones(n),rng.normal(size=(n,3))]
    e=rng.uniform(2,30,n)
    g=rng.uniform(.4,2.,n)
    v=rng.uniform(.02,.09,n)
    bloco=rng.integers(0,10,n)
    obs=rng.poisson(e)
    r=.6
    m=Momentos(e,v,g,x,bloco)
    z=m.medir(obs,r)
    for j in range(11):
        keep=bloco!=j-1
        y=obs/e
        w=1/(v+1/e)
        b=np.linalg.lstsq(x[keep]*np.sqrt(w[keep,None]),y[keep]*np.sqrt(w[keep]),rcond=None)[0]
        mu=x@b
        W=np.array([w*w*v,w*w*v*(g-1)])*keep
        yy=W@((y-mu)**2-y/e)
        arg=W@(v*mu**2)
        ref=arg[0]
        np.testing.assert_allclose(z[j,:,0],yy/ref,rtol=1.e-10)
        p=.037
        np.testing.assert_allclose(z[j,:,1:]@np.array([1,p,p*p]),W@(v*(mu-p*r*g)**2)/ref,rtol=1.e-10)
    # Sem estratificação, recuperar média e jackknife diretos.
    ok=rng.uniform(size=n)<.55
    y=rng.uniform(size=n)<.03
    ref=estimar(np.zeros(n,int),bloco,ok,y)
    jack=[y[ok&(bloco!=b)].mean() for b in range(10)]
    np.testing.assert_allclose([ref['p'],ref['ep']],[y[ok].mean(),np.std(jack)*3])
    print('Momentos, 10 exclusões e jackknife direto OK')


def produtos():
    for f in [*ROOT.glob('scripts/c8_*.py'),*ROOT.glob('src/campo/*.py')]:
        ast.parse(f.read_text())
    for ns,limite in [(64,50),(128,32),(256,4)]:
        with np.load(OUT/f'entrada/ns{ns}.npz') as f:
            h,n,real=f['hpix'],f['n'],f['real']
            assert n.shape==(len(h),limite,3)
            assert len(h)==len(np.unique(h)) and real.sum()==1414337
            assert np.all(n>=0)
            if ns==256:
                for i in range(4):
                    with np.load(ROOT/f'saidas/mocks/bin1/mock_{i:04d}.npz') as z:
                        assert n[:,i,2].sum()==z['n_aditiva'].sum()
                continue
        for i in range(limite):
            with np.load(OUT/f'multi/ceu{i:02d}.npz') as z:
                d=z[f'n{ns}']
                np.testing.assert_array_equal(d[0],n[:,i].T)
                if ns==64 and i<32:
                    np.testing.assert_array_equal(d.sum(2),z['n128'].sum(2))
    for nome in ['resumo_conjunta','resumo_campo','resumo_desenho']:
        t=pd.read_csv(OUT/f'{nome}.csv')
        mascara=(abs(t.vies)<.2)&(t.custo<1.2)&(t.cobertura.between(.55,.8))&(t.n>=30)
        np.testing.assert_array_equal(mascara,t.passa)
    t=pd.read_csv(OUT/'campo.csv')
    assert len(t)==278 and ((t.lo<t.A)&(t.A<t.hi)).all()
    t=pd.read_csv(OUT/'pureza.csv')
    assert (t.alvos==pd.read_csv(OUT/'auditoria.csv').alvos).all()
    assert ((t.nstar>0)&(t.nstar<t.nspec)&(t.nspec<=t.pareados)&(t.pareados<t.alvos)).all()
    q=pd.read_csv(OUT/'tendencias.csv')
    for k in ['alvos','nspec','nstar']:
        for _,grupo in q.groupby('mapa'):
            np.testing.assert_array_equal(grupo.groupby('bin')[k].sum(),t[k])
    t=pd.read_csv(OUT/'reais_campo.csv')
    for ns in (64,128):
        assert sorted(t[(t.ns==ns)&(t.forma=='ponte')]['bin'])==[1,2,3,4]
    assert {'direta','empirica'} <= set(t.forma)
    assert np.isfinite(t[['A','p','lo','hi','rh_A','rh_p']]).all().all()
    assert ((t.lo<t.A)&(t.A<t.hi)).all()
    arq=ROOT/'codex/RELATORIO-CODEX-8.md'
    for url in re.findall(r'\]\((\.\.[^)]+)\)',arq.read_text()):
        assert (arq.parent/url).exists(),url
    print('Céus, catálogos, 278 ajustes, critérios, mapas reais e links OK')


if __name__=='__main__':
    import sys
    metodos()
    if '--metodos' not in sys.argv:
        produtos()
