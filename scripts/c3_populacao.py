"""Mudança da amostra Main LRG por região e condições de observação."""
import os
from c3_exposicoes import OUT

import json
import numpy as np
import pandas as pd
from src import populacao as P

PASTA = OUT/"populacao"
ELLS = (50, 100, 200)


def holm(p):
    pos = np.argsort(p)
    itens = np.asarray(p)[pos]*np.arange(len(p), 0, -1)
    return np.maximum.accumulate(itens).clip(max=1.)[np.argsort(pos)]


def calcular():
    PASTA.mkdir(exist_ok=True)
    t = P.pixelizacao()
    dados = P.ler_catalogo(t)
    print("Contagens exatas", len(dados["pix"]), flush=True)
    limiar = np.median(dados["z"])
    tabela = np.genfromtxt(P.NZ, names=True)
    z = (tabela["zmin"]+tabela["zmax"])/2
    kernel = P.kernel_limber(z, ELLS)
    rng = np.random.default_rng(3502)
    meta = dict(limiar_z=limiar, n=len(dados["pix"]), faltantes_g=int(np.isnan(dados["g"]).sum()),
                arquivos=[str(P.arquivo(k).relative_to(P.ROOT)) for k in P.ARQUIVOS])
    resumo, distribuicao, impacto, densidade, quintis, nz = [], [], [], [], [], []
    for reg in ("sul", "decals", "des", "norte", "todos"):
        pix = np.ones(len(t["n"]), bool) if reg=="todos" else t["regiao"] == reg
        if reg=="sul":
            pix = t["regiao"] != "norte"
        mapas = P.MAPAS.copy()
        if reg in ("sul", "decals", "des"):
            pix &= np.isfinite(t["x"][P.VISITAS[0]])
            mapas += P.VISITAS
        escolha = pix[dados["pix"]]
        c = {k:v[escolha] for k,v in dados.items()}
        ind = np.cumsum(pix)[c["pix"]]-1
        areas = t["area"][pix]
        u, b = np.unique(t["pai"][pix], return_inverse=True)
        bloco = b[ind]
        sinais = rng.choice([-1., 1.], size=(3999,len(u)))
        amostra = {"todos":"combined", "norte":"north"}.get(reg, "south")
        alvo = tabela["bin_1_"+amostra]
        cal = {k:P.calibrar(c, z, alvo, k=="com_sigma") for k in ("com_sigma", "so_photoz")}
        meta[reg] = dict(objetos=len(ind), pixels=len(areas), area=float(areas.sum()),
                         blocos=len(u), n_spec=cal["com_sigma"][2], min_cel=cal["com_sigma"][3])
        for nome in mapas:
            v = t["x"][nome][pix]
            g, cortes = P.quintis(v, areas)
            q = g[ind]
            area = P.matriz(b,g,areas)
            n = P.matriz(bloco,q)
            h = P.matriz(bloco,q,c["z"] < limiar)
            info = dict(regiao=reg, mapa=nome)
            for j in range(5):
                a = g==j
                quintis.append(dict(**info, q=j+1, minimo=v[a].min(), maximo=v[a].max(),
                    media=np.average(v[a], weights=areas[a]), area=area[:,j].sum(),
                    n=n[:,j].sum(), densidade=n[:,j].sum()/area[:,j].sum(),
                    fracao_fracas=1-h[:,j].sum()/n[:,j].sum()))
            densidade.append(dict(**info, **P.decompor(n,h,area)))
            for campo in P.CAMPOS:
                s, r = P.distribuicoes(c[campo], bloco, q, len(u), sinais)
                resumo.append(dict(**info, campo=campo, **r))
                distribuicao.extend(dict(**info, campo=campo, **linha) for linha in s)
            for tipo, (cel, cond, _, _) in cal.items():
                res, local, dist = P.impacto(cel,cond,bloco,q,area,z,kernel)
                for e, l in enumerate(ELLS):
                    impacto.append(dict(**info, calibracao=tipo, ell=l,
                        **{k:float(v[e]) if np.ndim(v) else float(v) for k,v in res.items()},
                        **{f"rel_q{j+1}":local[j,e] for j in range(5)}))
                for j in range(5):
                    nz.extend(dict(**info, calibracao=tipo, q=j+1, z=zc, massa=pr)
                              for zc,pr in zip(z,dist[j]))
        print(reg, meta[reg], flush=True)
    df = pd.DataFrame(resumo)
    df["p_holm_regiao"] = df.groupby("regiao").p_bloco.transform(holm)
    df.to_csv(PASTA/"ks_medias.csv", index=False)
    for nome, data in [("distribuicoes", distribuicao), ("impacto", impacto), ("densidade", densidade),
                       ("quintis",quintis), ("nz", nz)]:
        pd.DataFrame(data).to_csv(PASTA/f"{nome}.csv", index=False)
    (PASTA/"meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    calcular()
