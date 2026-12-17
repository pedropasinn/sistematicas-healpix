"""Calibração em sementes 30000–31279, controle 31280–31535 e testes congelados."""
import sys
from c7_contexto import OUT, preparar
import numpy as np
import pandas as pd
from src.simtreino import contexto as C, resposta as I, medidas as B
from src.simtreino.entrada import gravar
from src import vazamento as V


def configurar(nomes, t, r, q, s):
    h = C.carregar(C.H5/"largo.npz")
    opcoes = {}
    for nome in nomes:
        if nome == "P10":
            m = C.carregar(OUT/"P10.npz")
            opcoes[nome] = (m.pop("q"), m, None)
        elif nome in ("H","cf5"):
            aj = C.cruzado(r,q,C.nulos(t,r),s,5) if nome == "cf5" else None
            opcoes[nome] = (q, h, aj)
        else:
            raise ValueError(nome)
    return opcoes


def banco_resposta(t, r, opcoes, w, tr):
    pasta = OUT/("pares" if list(opcoes)==["H","cf5"] else "pares_"+"_".join(opcoes))
    pasta.mkdir(exist_ok=True)
    for k, d, n0, n in I.pares(t,r,w,OUT):
        arq = pasta/f"{k}.npz"
        comum = OUT/"pares"/arq.name
        a = C.carregar(arq) if arq.exists() else {}
        if not a and comum.exists():
            a["limpo"] = C.carregar(comum)["limpo"]
        if "limpo" not in a:
            a["limpo"] = I.espectros(r, d, n0, np.ones_like(n0), tr)
        for nome, (q, m, aj) in opcoes.items():
            if nome not in a:
                p, x = I.estimar(n, q, w, m, aj)
                a[nome] = I.espectros(r,d,n,p,tr)
                a["x_"+nome] = x
        gravar(arq, **a)
        if (k+32-30000)%128 == 0:
            print("pares", k+32-30000, flush=True)
    lotes = [C.carregar(pasta/f"{k}.npz") for k in range(30000,31536,32)]
    return {k:np.vstack([a[k] for a in lotes])
            for k in ["limpo", *opcoes, *["x_"+nome for nome in opcoes]]}


def medir(nome, opcao, r, w, tr, ref, dados, banco):
    q, m, aj = opcao
    x, y, y0 = banco["x_"+nome], banco[nome], banco["limpo"]
    coef = I.aprender(x[:1280], y[:1280], y0[:1280])
    gravar(OUT/f"{nome}_I.npz", coef=coef, grupos=m["grupos"])
    sigma = ref.std(ddof=1)
    resumo, bandas, ceus = [], [], []
    bruto = C.H5/"bandas.csv"
    bs = pd.read_csv(bruto).query("metodo=='bruto' and familia in ['limpo','gauss']")
    def limpos(fam):
        v = bs[bs.familia==fam].sort_values(["i","ell"])
        return np.column_stack([ref if fam=="limpo" else np.full(10,np.nan),
                                v.auto.to_numpy().reshape(-1,6), v.cross.to_numpy().reshape(-1,6)])
    def registrar(fam, xx, yy, zero, rms=None, fracao=None):
        pred = I.corrigir(yy, xx, coef)
        z = xx@coef
        linha = dict(metodo=nome, familia=fam, n=len(xx), rms=rms, fracao=fracao,
                     ativos=np.mean(xx[:,:-1].sum(1)>0), ajuste_A=z[:,0].mean()/sigma)
        if fam != "gauss":
            for tag, v in (("antes", yy), ("depois", pred)):
                dif = (v[:,0]-zero[:,0])/sigma
                linha["desloc_"+tag] = dif.mean()
                linha["ep_"+tag] = dif.std(ddof=1)/np.sqrt(len(dif))
                linha["vies_"+tag] = (v[:,0].mean()-1)/sigma
                linha["ep_vies_"+tag] = v[:,0].std(ddof=1)/(sigma*np.sqrt(len(dif)))
        resumo.append(linha)
        for i in range(len(xx)):
            ceus.append(dict(metodo=nome, familia=fam, i=i, antes=yy[i,0], depois=pred[i,0],
                             referencia=zero[i,0], ajuste=z[i,0]))
        for j in range(1,13):
            out = dict(metodo=nome, familia=fam, ell=V.BORDAS[(j-1)%6],
                       tipo="auto" if j<=6 else "cross", R=1+z[:,j].mean())
            for k, v in (("antes", yy), ("depois", pred)):
                out[k], out["ep_"+k] = V.razao_medias(v[:,j],zero[:,j])
            bandas.append(out)
    registrar("reserva", x[1280:], y[1280:], y0[1280:])
    for fam, a in dados.items():
        n = a["n"].astype(float)
        f = np.broadcast_to(a["f"], n.shape)
        p, c = I.estimar(n,q,w,m,aj)
        d = dados["gauss" if fam=="gauss" else "limpo"]["d"]
        v = I.espectros(r,d,n,p,tr)
        zero = limpos("gauss" if fam=="gauss" else "limpo")
        if fam == "gauss":
            v[:,0] = np.nan
        rms = np.sqrt((p/f-1)**2@w).mean()
        frac = None
        if fam not in ("limpo","gauss"):
            frac = (np.sum((((f-1)*w)@q)**2, axis=1)/((f-1)**2@w)).mean()
        registrar(fam, c, v, zero, rms, frac)
    for tag, rows in (("resposta",resumo), ("transferencia",bandas), ("corrigidos",ceus)):
        df = pd.DataFrame(rows)
        df.to_csv(OUT/f"{nome}_{tag}.csv", index=False)
        if tag == "resposta":
            print(df.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    t,r,q,w,s,dados,ref,tr = preparar()
    opcoes = configurar(sys.argv[1:] or ["H","cf5"],t,r,q,s)
    banco = banco_resposta(t,r,opcoes,w,tr)
    dados.update(I.interacoes(r, dados["limpo"], w))
    dados["visitas"] = I.controle_p10(t,r,dados["limpo"],w)
    for nome, opcao in opcoes.items():
        medir(nome,opcao,r,w,tr,ref,dados,banco)
