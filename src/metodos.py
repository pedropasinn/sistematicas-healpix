"""Métodos de referência (A, A′, B, C) para estimar a seleção F(s).

Todos seguem a mesma interface: ajustar(n, fpix, s_treino, s_val, ...) devolve uma função
que prevê F em novos pixels. O laço de validação cruzada (prever_fora_da_dobra) garante
que cada pixel receba F̂ de um modelo que não o viu, e normaliza F̂ para média 1
ponderada por f_pix, de modo que os pesos 1/F̂ preservem o número de galáxias.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- utilidades

def padronizador(s):
    mu, sd = s.mean(0), s.std(0)
    sd[sd == 0] = 1.0
    return lambda x: (x - mu) / sd


def nbar(n, fpix):
    return n.sum() / fpix.sum()


def normalizar(F, fpix):
    return F / (np.sum(F * fpix) / np.sum(fpix))


# ---------------------------------------------------------------- A: linear / quadrática

def ajustar_linear(n, fpix, s, quad=False, **_):
    z = padronizador(s)
    def X(x):
        u = z(x)
        return np.column_stack([np.ones(len(u)), u, u**2]) if quad else np.column_stack([np.ones(len(u)), u])
    t = n / (fpix * nbar(n, fpix))
    w = fpix
    A = X(s)
    coef = np.linalg.lstsq(A * np.sqrt(w)[:, None], t * np.sqrt(w), rcond=None)[0]
    return lambda x: np.clip(X(x) @ coef, 0.05, None)


# ---------------------------------------------------------------- A′: GAM de Poisson

def ajustar_gam(n, fpix, s, n_splines=10, lam=10.0, **_):
    from pygam import PoissonGAM, s as sp
    z = padronizador(s)
    termos = sp(0, n_splines=n_splines, lam=lam)
    for k in range(1, s.shape[1]):
        termos += sp(k, n_splines=n_splines, lam=lam)
    nb = nbar(n, fpix)
    g = PoissonGAM(termos, max_iter=40)
    g.fit(z(s), n, exposure=nb * fpix)
    return lambda x: np.asarray(g.predict_mu(z(x)), float)   # μ por unidade de exposição = F


# ---------------------------------------------------------------- B: boosting de Poisson

def ajustar_boost(n, fpix, s, s_val=None, n_val=None, fpix_val=None, semente=0, num_threads=10, **_):
    import lightgbm as lgb
    nb = nbar(n, fpix)
    par = dict(objective="poisson", learning_rate=0.05, num_leaves=15, min_data_in_leaf=2000,
               feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
               verbose=-1, seed=semente, num_threads=num_threads)
    tr = lgb.Dataset(s, n, init_score=np.log(nb * fpix))
    vs = [lgb.Dataset(s_val, n_val, init_score=np.log(nb * fpix_val))] if s_val is not None else []
    cb = [lgb.early_stopping(50, verbose=False)] if vs else []
    m = lgb.train(par, tr, num_boost_round=2000, valid_sets=vs, callbacks=cb)
    return lambda x: np.exp(m.predict(x, raw_score=True))


# ---------------------------------------------------------------- C: rede com perda de Poisson

def ajustar_rede(n, fpix, s, s_val=None, n_val=None, fpix_val=None, semente=0,
                 camadas=(20, 20, 20), lr=1e-3, lote=4096, epocas=300, paciencia=15, l2=1e-5, **_):
    import torch
    torch.manual_seed(semente)
    import os
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 10)))
    z = padronizador(s)
    nb = nbar(n, fpix)
    dims = [s.shape[1], *camadas]
    blocos = []
    for a, b in zip(dims[:-1], dims[1:]):
        blocos += [torch.nn.Linear(a, b), torch.nn.ReLU()]
    rede = torch.nn.Sequential(*blocos, torch.nn.Linear(dims[-1], 1), torch.nn.Softplus())
    opt = torch.optim.Adam(rede.parameters(), lr=lr, weight_decay=l2)
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rede = rede.to(disp)
    T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=disp)
    X, N, E = T(z(s)), T(n), T(nb * fpix)
    if s_val is not None:
        Xv, Nv, Ev = T(z(s_val)), T(n_val), T(nb * fpix_val)

    def perda(Xb, Nb, Eb):
        lam = Eb * rede(Xb).squeeze(1) + 1e-8
        return (lam - Nb * torch.log(lam)).mean()

    melhor, estado, espera = np.inf, None, 0
    for _ in range(epocas):
        rede.train()
        for idx in torch.randperm(len(X), device=disp).split(lote):
            opt.zero_grad()
            l = perda(X[idx], N[idx], E[idx])
            l.backward()
            opt.step()
        if s_val is None:
            continue
        rede.eval()
        with torch.no_grad():
            lv = perda(Xv, Nv, Ev).item()
        if lv < melhor - 1e-6:
            melhor, espera = lv, 0
            estado = {k: v.clone() for k, v in rede.state_dict().items()}
        else:
            espera += 1
            if espera >= paciencia:
                break
    if estado is not None:
        rede.load_state_dict(estado)
    rede.eval()

    def prever(x):
        with torch.no_grad():
            return rede(T(z(x))).squeeze(1).cpu().numpy().astype(float)
    return prever


METODOS = {
    "linear": lambda **k: ajustar_linear(**k),
    "quadratica": lambda **k: ajustar_linear(quad=True, **k),
    "gam": lambda **k: ajustar_gam(**k),
    "boost": lambda **k: ajustar_boost(**k),
    "rede": lambda **k: ajustar_rede(**k),
}


def prever_fora_da_dobra(metodo, n, fpix, s, dobras, sementes=(0,), **opcoes):
    """Para cada dobra k: teste = k, validação = k+1, treino = resto. Média sobre sementes."""
    K = int(dobras.max()) + 1
    F = np.zeros(len(n))
    for k in range(K):
        te = dobras == k
        va = dobras == (k + 1) % K
        tr = ~(te | va)
        prev = []
        for sem in sementes:
            f = METODOS[metodo](n=n[tr], fpix=fpix[tr], s=s[tr], s_val=s[va], n_val=n[va],
                                fpix_val=fpix[va], semente=sem, **opcoes)
            prev.append(f(s[te]))
        F[te] = np.mean(prev, axis=0)
    return normalizar(F, fpix)


# ------------------------------------------- C em lote: as K dobras treinadas juntas (GPU)

def prever_rede_lote(n, fpix, s, dobras, semente=0, camadas=(20, 20, 20), lr=1e-3, lote=4096,
                     epocas=300, paciencia=15, l2=1e-5):
    """Mesmo modelo, otimizador e parada de `ajustar_rede`, mas as K redes (uma por dobra) são
    treinadas em paralelo como pesos empilhados (K, entrada, saída): na GPU sai ~K vezes mais
    rápido. Adam e weight decay agem elemento a elemento, então cada dobra evolui como se
    estivesse sozinha; a dobra que esgota a paciência fica congelada no melhor estado.
    Diferença: por época cada dobra dá o mesmo número de passos (o da menor dobra de treino)."""
    import torch
    torch.manual_seed(semente)
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    K = int(dobras.max()) + 1
    T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=disp)
    te = [dobras == k for k in range(K)]
    va = [dobras == (k + 1) % K for k in range(K)]
    tr = [~(te[k] | va[k]) for k in range(K)]
    X = []
    for k in range(K):
        mu, sd = s[tr[k]].mean(0), s[tr[k]].std(0)
        sd[sd == 0] = 1.0
        X.append((s - mu) / sd)
    X = T(np.stack(X))                                            # K × N × d
    N = T(n)
    E = T(np.stack([nbar(n[tr[k]], fpix[tr[k]]) * fpix for k in range(K)]))   # K × N
    dims = [s.shape[1], *camadas, 1]
    W, B = [], []
    for a, b in zip(dims[:-1], dims[1:]):                         # inicialização do nn.Linear
        lim = 1 / np.sqrt(a)
        W.append(torch.empty(K, a, b, device=disp).uniform_(-lim, lim).requires_grad_())
        B.append(torch.empty(K, 1, b, device=disp).uniform_(-lim, lim).requires_grad_())
    opt = torch.optim.Adam(W + B, lr=lr, weight_decay=l2)

    def rede(x):                                                  # x: K × m × d
        for i, (w, b) in enumerate(zip(W, B)):
            x = torch.baddbmm(b, x, w)
            x = torch.relu(x) if i < len(W) - 1 else torch.nn.functional.softplus(x)
        return x.squeeze(2)

    def perda_por_dobra(idx):                                     # idx: K × m
        x = torch.gather(X, 1, idx[..., None].expand(-1, -1, X.shape[2]))
        lam = torch.gather(E, 1, idx) * rede(x) + 1e-8
        return (lam - N[idx] * torch.log(lam)).mean(1)

    itr = [T(np.flatnonzero(t)).long() for t in tr]
    iva = [T(np.flatnonzero(v)).long() for v in va]
    mtr = min(len(i) for i in itr)
    Lv = max(len(i) for i in iva)                                 # validação com enchimento + máscara
    ival = torch.stack([torch.cat([i, i[:1].repeat(Lv - len(i))]) for i in iva])
    mval = torch.stack([(torch.arange(Lv, device=disp) < len(i)).float() for i in iva])
    melhor = np.full(K, np.inf)
    espera = np.zeros(K, int)
    ativo = np.ones(K, bool)
    estado = [None] * K
    for _ in range(epocas):
        perm = torch.stack([i[torch.randperm(len(i), device=disp)[:mtr]] for i in itr])
        mascara = T(ativo)[:, None]
        for j in range(0, mtr, lote):
            opt.zero_grad()
            (perda_por_dobra(perm[:, j:j + lote]).mul(mascara[:, 0]).sum()).backward()
            for p in W + B:                                       # dobras paradas não andam
                p.grad.mul_(mascara.view(K, *([1] * (p.dim() - 1))))
            opt.step()
        with torch.no_grad():                                     # validação na dobra inteira
            x = torch.gather(X, 1, ival[..., None].expand(-1, -1, X.shape[2]))
            lam = torch.gather(E, 1, ival) * rede(x) + 1e-8
            lv = (((lam - N[ival] * torch.log(lam)) * mval).sum(1) / mval.sum(1)).tolist()
        for k in range(K):
            if not ativo[k]:
                continue
            if lv[k] < melhor[k] - 1e-6:
                melhor[k], espera[k] = lv[k], 0
                estado[k] = [p[k].detach().clone() for p in W + B]
            else:
                espera[k] += 1
                ativo[k] = espera[k] < paciencia
        if not ativo.any():
            break
    with torch.no_grad():
        for k in range(K):
            for p, v in zip(W + B, estado[k]):
                p[k] = v
        out = rede(X).cpu().numpy()
    F = np.zeros(len(n))
    for k in range(K):
        F[te[k]] = out[k][te[k]]
    return normalizar(F, fpix)
