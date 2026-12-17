"""Testa outros cortes de brilho e examina a mistura após pesos por pixel."""
from c3_populacao import OUT, PASTA, P
import numpy as np
import pandas as pd


def main():
    t = P.pixelizacao()
    c = P.ler_catalogo(t)
    mascara = np.isfinite(t["x"]["seeing_q10_r"])
    sel = mascara[c["pix"]]
    limiares = np.quantile(c["z"], [.35, .5, .65])
    obj = np.cumsum(mascara)[c["pix"][sel]]-1
    mag = c["z"][sel]
    a = t["area"][mascara]
    pai = np.unique(t["pai"][mascara], return_inverse=True)[1]
    pesos = {"bruto":np.ones(len(a))}
    for arq, nomes in [("F_b8", ["boost_16", "boost_46"]), ("F_gam_b8", ["gam_16", "gam_46"])]:
        with np.load(OUT/f"{arq}.npz") as z:
            np.testing.assert_array_equal(t["hpix"][mascara], z["hpix"])
            for k in nomes:
                pesos[k] = 1/z[k]
    linhas = []
    for nome in P.MAPAS+P.VISITAS:
        g, _ = P.quintis(t["x"][nome][mascara], a)
        area = P.matriz(pai,g,a)
        for modelo, w in pesos.items():
            n = P.matriz(pai, g, w*t["n"][mascara])
            for corte in limiares:
                h = np.bincount(obj, weights=(mag<corte), minlength=len(a))
                cont = P.matriz(pai, g, w*h)
                linhas.append(dict(mapa=nome, modelo=modelo, corte=corte, **P.decompor(n,cont,area)))
    pd.DataFrame(linhas).to_csv(PASTA/"sensibilidade.csv", index=False)


if __name__ == "__main__":
    main()
