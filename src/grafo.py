"""Método E: rede em grafo sobre o HEALPix (estilo DeepSphere) para estimar F.

A rede recebe só os mapas de sistemática de todos os pixels (transdutiva: os mapas não
são rótulos), e a perda de Poisson usa só os pixels de treino. Convolução de Chebyshev
de ordem K sobre o laplaciano normalizado do grafo dos 8 vizinhos; com L camadas, o
campo receptivo é L·(K−1) anéis de pixels (~0,23° cada em nside 256).
"""
from __future__ import annotations

import numpy as np


def laplaciano(hpix, nside):
    """L̃ = L − I = −D^{-1/2} A D^{-1/2} (λ_max ≈ 2), só entre pixels válidos."""
    import healpy as hp
    import scipy.sparse as sp
    pos = np.full(hp.nside2npix(nside), -1, np.int64)
    pos[hpix] = np.arange(len(hpix))
    viz = hp.get_all_neighbours(nside, hpix)            # 8 × N
    lin = np.repeat(np.arange(len(hpix))[None, :], 8, 0).ravel()
    col = np.where(viz.ravel() >= 0, pos[np.maximum(viz.ravel(), 0)], -1)
    ok = col >= 0
    A = sp.coo_matrix((np.ones(ok.sum()), (lin[ok], col[ok])), shape=(len(hpix),) * 2).tocsr()
    A = ((A + A.T) > 0).astype(np.float32)
    d = np.asarray(A.sum(1)).ravel()
    dinv = 1.0 / np.sqrt(np.maximum(d, 1))
    return (-sp.diags(dinv) @ A @ sp.diags(dinv)).tocoo()


def _rede(entradas, larg, camadas, K, torch):
    class Cheb(torch.nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.lin = torch.nn.Linear(a * K, b)

        def forward(self, x, L):
            Tx = [x, torch.sparse.mm(L, x)]
            for _ in range(2, K):
                Tx.append(2 * torch.sparse.mm(L, Tx[-1]) - Tx[-2])
            return self.lin(torch.cat(Tx[:K], 1))

    class Rede(torch.nn.Module):
        def __init__(self):
            super().__init__()
            dims = [entradas] + [larg] * camadas
            self.conv = torch.nn.ModuleList(Cheb(a, b) for a, b in zip(dims[:-1], dims[1:]))
            self.saida = torch.nn.Linear(larg, 1)

        def forward(self, x, L):
            for c in self.conv:
                x = torch.relu(c(x, L))
            return torch.nn.functional.softplus(self.saida(x)).squeeze(1)
    return Rede()


def prever_grafo(n, fpix, s, hpix, dobras, nside=256, K=5, camadas=3, larg=32, lr=3e-3,
                 epocas=3000, paciencia=100, l2=1e-5, semente=0, Lt=None, log=None):
    import torch
    torch.manual_seed(semente)
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Lt = laplaciano(hpix, nside) if Lt is None else Lt
    L = torch.sparse_coo_tensor(np.vstack([Lt.row, Lt.col]), Lt.data.astype(np.float32),
                                Lt.shape, device=disp).coalesce()
    Tt = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=disp)
    F = np.zeros(len(n))
    Kd = int(dobras.max()) + 1
    for k in range(Kd):
        te, va = dobras == k, dobras == (k + 1) % Kd
        tr = ~(te | va)
        mu, sd = s[tr].mean(0), s[tr].std(0) + 1e-12
        X = Tt((s - mu) / sd)
        nb = n[tr].sum() / fpix[tr].sum()
        N, E = Tt(n), Tt(nb * fpix)
        mtr, mva = Tt(tr).bool(), Tt(va).bool()
        rede = _rede(s.shape[1], larg, camadas, K, torch).to(disp)
        opt = torch.optim.Adam(rede.parameters(), lr=lr, weight_decay=l2)
        melhor, estado, espera = np.inf, None, 0
        for ep in range(epocas):
            rede.train()
            opt.zero_grad()
            lam = E * rede(X, L) + 1e-8
            perda = (lam - N * torch.log(lam))
            perda[mtr].mean().backward()
            opt.step()
            with torch.no_grad():
                lv = perda[mva].mean().item()
            if lv < melhor - 1e-7:
                melhor, espera = lv, 0
                estado = {a: b.clone() for a, b in rede.state_dict().items()}
            else:
                espera += 1
                if espera >= paciencia:
                    break
        rede.load_state_dict(estado)
        rede.eval()
        with torch.no_grad():
            F[te] = rede(X, L).cpu().numpy()[te]
        if log:
            log(f"dobra {k}: {ep + 1} épocas, perda val {melhor:.5f}")
    return F / (np.sum(F * fpix) / np.sum(fpix))
