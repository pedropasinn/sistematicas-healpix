"""Amostragem em lotes. Executar da raiz com python -B scripts/c4_rodar.py."""
import argparse
import os
from pathlib import Path
import sys
import time

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
cache = RAIZ/'saidas/c4/cache'
cache.mkdir(parents=True, exist_ok=True)
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
for k in ('TMPDIR', 'MPLCONFIGDIR', 'XDG_CACHE_HOME'):
    os.environ[k] = str(cache)
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false'
os.environ['JAX_PLATFORMS'] = 'cpu'
if hasattr(os, 'sched_getaffinity'):
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, cpus[:4])

import numpy as np

from src.campo.dados import OUT, FAMILIAS, montar
from src.campo.posterior import Modelo, atualizar_a, atualizar_p, intercalar


def amostrar(m, n, rng, aquecer, amostras, passo, prob, fixo, verbose=False, global_=False):
    from src.campo.hmc import Campo
    inicio = time.monotonic()
    campo = Campo(m, n)
    p = np.full(n.shape[1], fixo or 0., float)
    a = np.ones_like(p)
    e = m.e[:, None]
    # Inicialização dispersa com ruído próximo da incerteza condicional.
    y = (np.log((n+15)/(e+15)) + m.v0[:, None]
         + rng.normal(size=n.shape)/np.sqrt(m.diag[:, None]+e))
    somas = np.zeros((3, *y.shape))
    amostras_b = []
    tracos = []
    var_b = np.sum((m.X@m.cov_b)*m.X, axis=1)[:, None]
    for it in range(-aquecer, amostras):
        h = (min(.32, passo) if it < -aquecer+5 else passo)*rng.uniform(.89, 1.11)
        passos = max(1, round(rng.uniform(1.15, 2.25)/h))
        y, ay, ratio = campo.passo(y, a, p, rng, h, passos)
        if fixo is None:
            y, p, ap = atualizar_p(m, n, y, a, p, rng, prob)
        else:
            ap = np.ones(len(a), bool)
        extras = []
        if global_:
            if fixo is not None:
                raise ValueError('Transporte conjunto requer p livre')
            y, a, p, extras = intercalar(m, n, y, a, p, prob, rng)
        a, aa, raob = atualizar_a(m, y, a, rng)
        if not np.all(np.isfinite(ratio)) or not np.isfinite(a).all():
            raise ValueError('Trajetória não finita')
        tracos.append(np.array([a, p, raob, ay, ap, aa, ratio, *extras]))
        if verbose and (it == 0 or it == amostras-1 or it == -aquecer):
            print(it, 'tempo', round(time.monotonic()-inicio, 2), 'traços',
                  np.round(np.mean(tracos[-50:], axis=(0, 2)), 5), flush=True)
        if it >= 0:
            b = m.B@(y+m.v0[:, None]*(a-1))
            if np.any(abs(b[0])+10*np.sqrt(a*m.cov_b[0, 0]) >= 1):
                raise ValueError('O truncamento do intercepto não é desprezível')
            amostras_b.append(b)
            if it % 4 == 0:
                # E[exp(±Xb)|y,a] inclui a variância condicional dos coeficientes.
                xb = m.X@b
                var = var_b*a
                somas[0] += np.expm1(y-m.v0[:, None]-xb+.5*var)
                somas[1] += np.exp(xb+.5*var)
                somas[2] += m.g[:, None]*p
    return np.array(tracos), np.array(amostras_b), somas/((amostras+3)//4)


def rodar(args):
    if args.montar:
        montar(args.ns)
        return
    tempo = time.monotonic()
    m = Modelo(args.ns, args.modelo)
    pasta = OUT/args.nome/f'ns{args.ns}'/args.modelo
    pasta.mkdir(exist_ok=True, parents=True)
    for primeiro in range(args.inicio, args.fim, args.lote):
        ids = list(range(primeiro, min(args.fim, primeiro+args.lote)))
        for fam in args.familias:
            arq = pasta/f'{fam}_{primeiro:02d}_{ids[-1]:02d}.npz'
            if arq.exists() and not args.refazer:
                with np.load(arq) as salvo:
                    if (bool(salvo.get('global_',False)) != args.intercalar or len(salvo['tr']) != args.aquecer+args.amostras or
                            any(salvo[k] != getattr(args, k)
                                for k in ('aquecer','semente','passo','prob'))):
                        raise ValueError(f'Configuração diferente em {arq}. Escolha outro --nome.')
                continue
            n = m.n[:, ids, FAMILIAS.index(fam)].astype(float)
            # Mesmo fluxo por versão e por modelo para reduzir erro pareado.
            rng = np.random.default_rng([args.semente, args.ns, primeiro])
            fixo = 0. if m.nome == 'referencia' else None
            if m.nome == 'oraculo':
                fixo = .03 if fam == 'aditiva' else 0.
            tr, b, mapas = amostrar(m, n, rng, args.aquecer, args.amostras, args.passo,
                                    args.prob, fixo, args.verbose, args.intercalar)
            par = arq.with_suffix('.parcial.npz')
            np.savez(par, ids=ids, tr=tr, b=b, mapas=mapas.astype('f4'), aquecer=args.aquecer,
                     semente=args.semente, passo=args.passo, prob=args.prob, vref=m.vref, global_=args.intercalar)
            par.replace(arq)
            print(arq.name, 'tempo acumulado', round(time.monotonic()-tempo, 1),
                  'aceite, A, p', np.round(tr[args.aquecer:, [3,0,1]].mean((0,2)), 5), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ns', type=int, default=64, choices=[64,128])
    p.add_argument('--montar', action='store_true')
    p.add_argument('--nome', default='principal')
    p.add_argument('--modelo', default='restrito')
    p.add_argument('--familias', nargs='+', default=list(FAMILIAS), choices=FAMILIAS)
    p.add_argument('--lote', type=int, default=4)
    p.add_argument('--inicio', type=int, default=0)
    p.add_argument('--fim', type=int, default=50)
    p.add_argument('--semente', type=int, default=413)
    p.add_argument('--aquecer', type=int, default=48)
    p.add_argument('--amostras', type=int, default=256)
    p.add_argument('--passo', type=float, default=.71)
    p.add_argument('--prob', type=float, default=.5)
    p.add_argument('--intercalar', action='store_true')
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--refazer', action='store_true')
    args = p.parse_args()
    if not (0 <= args.inicio < args.fim <= 50 and 0 < args.prob < 1):
        p.error('Use sementes locais 0–49 e probabilidade entre zero e um')
    if args.lote < 1 or args.aquecer < 0 or args.amostras < 8 or args.passo <= 0:
        p.error('Confira tamanho de lote, aquecimento, amostras e passo')
    rodar(args)
