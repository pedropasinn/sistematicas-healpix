"""Auditoria do teste congelado e dos deslocamentos das estatísticas."""
from c7_ambiente import OUT
import numpy as np
import pandas as pd

from src.simtreino.contexto import H5
from src.vazamento import FAMILIAS, razao_medias

ORDEM = list(FAMILIAS[2:])
TESTE = ORDEM[:-1]


def resultados():
    c5 = pd.read_csv(H5/"ceus.csv")
    rms = c5.query("metodo=='linear16'").groupby("familia").rms.mean().loc[ORDEM]
    base = pd.read_csv(H5/"bandas.csv")
    base = base[base.familia.isin(["gauss","limpo"])]
    rows, pot, limites = [], [], []
    for nome in ("H","cf2","cf5","gls","invariante","P10"):
        resumo = pd.read_csv(OUT/f"{nome}_resumo.csv").set_index("familia").loc[ORDEM]
        np.testing.assert_allclose(resumo.desloc, resumo.oraculo+resumo.outro_oraculo+
                                   resumo.proprio_outro, atol=1.e-10)
        ind = pd.read_csv(OUT/f"{nome}_ceus.csv")
        if nome == "H":
            h = c5[c5.metodo=="largo"].merge(ind,on=["familia","i"])
            assert len(h)==360
            for k in ("A","rms"):
                np.testing.assert_allclose(h[k+"_x"], h[k+"_y"], atol=1.e-11)
        if nome == "cf5":
            rng = np.random.default_rng(71239)
            b = rng.integers(0,50,(10000,50))
            amp = ind.pivot(index="i",columns="familia",values="A")
            ref = amp.limpo.to_numpy()[b]
            for fam in TESTE:
                x = amp[fam].to_numpy()[b]
                for k, v in (("vies",x-1),("desloc",x-ref)):
                    amostra = v.mean(1)/ref.std(1,ddof=1)
                    lo,hi = np.quantile(amostra,[.025,.975])
                    limites.append(dict(familia=fam,tipo=k,inf=lo,sup=hi))
        bandas = pd.read_csv(OUT/f"{nome}_bandas.csv")
        ok = 0
        for fam in ("gauss","limpo"):
            for l in (2,80):
                df = base[(base.familia==fam)&(base.ell==l)].sort_values("i")
                alt = bandas[(bandas.familia==fam)&(bandas.ell==l)].sort_values("i")
                for k in ("auto","cross"):
                    y = df[df.metodo=="bruto"][k].to_numpy()
                    p, ep = razao_medias(y-alt[k].to_numpy(), y)
                    b, eb = razao_medias(y-df[df.metodo=="bloco8"][k].to_numpy(),y)
                    if k=="auto":
                        ok += int(abs(p)<abs(b))
                    pot.append(dict(familia=fam,ell=l,metodo=nome,tipo=k,perda=p,ep=ep,
                                    bloco8=b,ep_bloco8=eb))
        for cal in ([False,True] if nome in ("H","cf5","P10") else [False]):
            vies = resumo.vies.loc[TESTE]
            if cal:
                i = pd.read_csv(OUT/f"{nome}_resposta.csv").set_index("familia")
                np.testing.assert_allclose(i.loc[ORDEM].vies_antes,resumo.vies,atol=1.e-9)
                np.testing.assert_allclose(i.loc[ORDEM].rms,resumo.rms,atol=1.e-10)
                assert (i.loc[["limpo","gauss"]].ativos==0).all()
                vies = i.loc[TESTE].vies_depois
            nf, na = int((resumo.rms<rms).sum()), int((abs(vies)<.2).sum())
            rows.append(dict(metodo=nome+("+I" if cal else ""),F=nf,potencia=ok,A=na,
                             passa=nf>=3 and ok==4 and na==4))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"placar.csv",index=False)
    pd.DataFrame(limites).to_csv(OUT/"intervalos_cf5.csv",index=False)
    pd.DataFrame(pot).to_csv(OUT/"nulos.csv",index=False)
    print(df.to_string(index=False))
    print(pd.DataFrame(limites).to_string(index=False))


if __name__ == "__main__":
    resultados()
