"""Comparação pré-especificada dos contextos no mesmo lote."""
from c7_ambiente import OUT

import numpy as np
import pandas as pd

from src.simtreino import contexto as C, modelo as M, medidas as B
from src.simtreino.entrada import gravar
from src import vazamento as V


def validacao(t, r, q, w):
    pasta = OUT/"validacao"
    pasta.mkdir(exist_ok=True)
    if not (pasta/"completo").exists():
        dados = {}
        fora = B.adversario(r, q, w)
        for i in range(50):
            for fam, d, n, f in B.ceus(t, r, i, fora):
                if fam not in dados:
                    dados[fam] = dict(n=[], f=f, d=[])
                dados[fam]["n"].append(n.astype(np.int32))
                if fam in ("limpo", "gauss"):
                    dados[fam]["d"].append(d)
        for fam, a in dados.items():
            gravar(pasta/(fam+".npz"), **a)
        (pasta/"completo").write_text("50 lognormais e 10 gaussianos")
    return {fam: C.carregar(pasta/(fam+".npz")) for fam in (*V.FAMILIAS, "fora")}


def matriz(n, p, e, tr):
    """Céu i corrigido com a estimativa produzida no céu j."""
    return ((n*(n-1))@(1/p**2).T-2*(n*e)@(1/p).T+e@e)/tr


def troca(mat, oraculo, ref):
    sigma = ref.std(ddof=1)
    def medidas(i):
        a = mat[np.ix_(i, i)]
        proprio = np.trace(a)/len(i)
        outro = (a.sum()-np.trace(a))/(len(i)*(len(i)-1))
        ideal = oraculo[i].mean()
        return np.array([ideal-ref[i].mean(), outro-ideal, proprio-outro,
                         proprio-ref[i].mean(), proprio-1])/sigma
    ids = np.arange(len(mat))
    media = medidas(ids)
    jk = np.array([medidas(ids[ids != i]) for i in ids])
    ep = jk.std(0)*np.sqrt(len(ids)-1)
    row = {}
    for nome, v, s in zip(("oraculo", "outro_oraculo", "proprio_outro", "desloc", "vies"), media, ep):
        row[nome], row["ep_"+nome] = v, s
    return row


def avaliar(nome, r, dados, ref, tr, prever, w):
    linhas, individual, espectros = [], [], []
    for fam, a in dados.items():
        n, f = a["n"].astype(float), a["f"]
        p, ativo = prever(n)
        np.testing.assert_allclose(p@w, 1., atol=1.e-9)
        assert np.all(p > 0.)
        rms = np.sqrt((p/f-1)**2@w)
        linha = dict(metodo=nome, familia=fam, rms=rms.mean(), ativo=ativo.mean())
        mat = matriz(n, p, r["e"], tr)
        if fam != "gauss":
            ideal = np.array([B.amplitude(x, r["e"], f, tr) for x in n])
            linha.update(troca(mat, ideal, ref))
        linhas.append(linha)
        d = a["d"] if len(a["d"]) else dados["limpo"]["d"]
        for i, (cont, pred, delta) in enumerate(zip(n, p, d)):
            chave = dict(i=i, metodo=nome, familia=fam)
            individual.append(dict(**chave, rms=rms[i], ativo=ativo[i],
                                   A=mat[i,i] if fam!="gauss" else np.nan))
            if fam in ("limpo", "gauss") or nome in ("H", "P10"):
                v, medir = B.espectros(r, V.contraste(delta, r["fpix"]))
                auto, cross = medir(cont, pred)
                for l, y, z, x in zip(V.BORDAS, auto, cross, v):
                    espectros.append(dict(**chave, ell=l, auto=y, cross=z, verdade=x))
    for tag, rows in (("resumo", linhas), ("ceus", individual), ("bandas", espectros)):
        df = pd.DataFrame(rows)
        df.to_csv(OUT/f"{nome}_{tag}.csv", index=False)
        if tag == "resumo":
            print(df.round(6).to_string(index=False), flush=True)


def preparar():
    t, r, q, w, s = C.dados_base(OUT)
    dados = validacao(t, r, q, w)
    tr = r["e"]**2@B.variancias(t, r)
    ref = np.array([B.amplitude(x, r["e"], 1., tr) for x in dados["limpo"]["n"]])
    return t, r, q, w, s, dados, ref, tr


def direto(n, w, q, m):
    p, _, ativo, _ = M.prever(n, w, q, m)
    return p, ativo.astype(float)


if __name__ == "__main__":
    import sys
    t, r, q, w, s, dados, ref, tr = preparar()
    print("Referência", tr, ref.mean(), ref.std(ddof=1), flush=True)
    for etapa in sys.argv[1:]:
        if etapa == "cruzado":
            h = C.carregar(C.H5/"largo.npz")
            avaliar("H", r, dados, ref, tr, lambda n: direto(n,w,q,h), w)
            nulos = C.nulos(t,r)
            for k in (2, 5):
                aj = C.cruzado(r, q, nulos, s, k)
                avaliar(f"cf{k}", r, dados, ref, tr, lambda n: C.aplicar(n,q,w,aj), w)
                del aj
        elif etapa == "gls":
            aj = C.gls(t, r, q, C.nulos(t,r), s)
            avaliar("gls", r, dados, ref, tr, lambda n: C.aplicar(n,q,w,aj), w)
        elif etapa in ("invariante", "P10"):
            q0, m = C.extensao(t, r, q, w, s, etapa)
            gravar(OUT/(etapa+".npz"), q=q0, **m)
            avaliar(etapa, r, dados, ref, tr, lambda n: direto(n,w,q0,m), w)
        else:
            raise ValueError(etapa)
