"""Etapa opcional após c7_a100.py. Recalibre CF5 na própria resolução, sem parâmetros de 64."""
import argparse
import itertools
import json

from c7_ambiente import OUT
import numpy as np
import pandas as pd

from src import vazamento as V
from src.simtreino import contexto as C, entrada as E, medidas as B, modelo as M, resposta as I


def executar(pasta, pares):
    cfg = json.loads((pasta/"config.json").read_text())
    t, r = E.entrada(OUT,cfg["ns"])
    a = C.carregar(pasta/"base.npz")
    np.testing.assert_array_equal(r["hpix"],a["hpix"])
    q,w = a["q"],a["w"]
    aj = []
    for j in range(5):
        m = C.carregar(pasta/f"parte{j}.npz")
        aj.append((m.pop("idx"),m.pop("d"),m))
    ck = C.carregar(pasta/"checkpoint.npz")
    assert int(ck["pronto"]) == cfg["treino"]
    h = M.ajustar(ck["momentos"],cfg["treino"],2,list(range(7)))
    h["limiar"] = 0.  # só probabilidades do contexto completo, decisão sempre de CF5
    tr = r["e"]**2@B.variancias(t,r)
    destino = pasta/"I"
    destino.mkdir(exist_ok=True)
    E.INICIO = 30000
    for _ in E.banco(t,r,destino,pares):
        pass
    particoes = []
    for k, d, n0, n in itertools.islice(I.pares(t,r,w,destino), pares//32):
        arq = destino/f"par_{k}.npz"
        if not arq.exists():
            p,x = I.estimar(n,q,w,h,aj)
            y = I.espectros(r,d,n,p,tr)
            y0 = I.espectros(r,d,n0,np.ones_like(n0),tr)
            E.gravar(arq,x=x,y=y,y0=y0)
        particoes.append(C.carregar(arq))
        print("Pares de calibração",len(particoes)*32,flush=True)
    x,y,y0 = [np.vstack([a[k] for a in particoes]) for k in ("x","y","y0")]
    nt = pares-32*max(1,pares//192)
    if nt < 32:
        raise ValueError("Número insuficiente de pares")
    coef = I.aprender(x[:nt],y[:nt],y0[:nt])
    E.gravar(destino/"coef.npz",coef=coef,nt=nt,pares=pares)
    corrigido = I.corrigir(y[nt:],x[nt:],coef)
    E.gravar(destino/"reserva.npz",antes=y[nt:],depois=corrigido,limpo=y0[nt:])
    linhas, bandas = [], []
    for i,arq in enumerate(sorted(pasta.glob("validacao_??.npz"))):
        etapa = destino/arq.name
        if not etapa.exists():
            with np.load(arq) as z:
                n = np.stack([z[f+"_n"] for f in V.FAMILIAS[1:]]).astype(float)
                p,x = I.estimar(n,q,w,h,aj)
                np.testing.assert_allclose(p,np.stack([z[f+"_p"] for f in V.FAMILIAS[1:]]),atol=1.e-8)
            # O campo latente entra apenas no diagnóstico do cruzado.
            rng = np.random.default_rng(np.random.SeedSequence(i).spawn(1)[0])
            d = E.mocks.campo_lognormal(t["hpix"],256,t["cg"],rng)
            delta = r["media"](d.astype(np.float32).astype(float))
            yy = I.espectros(r,np.broadcast_to(delta,n.shape),n,p,tr)
            bruto = I.espectros(r,[delta],n[:1],np.ones_like(p[:1]),tr)
            E.gravar(etapa,x=x,y=yy,bruto=bruto)
        z = C.carregar(etapa)
        antes, zero = z["y"],z["bruto"][0]
        depois = I.corrigir(antes,z["x"],coef)
        for j,fam in enumerate(V.FAMILIAS[1:]):
            linhas.append(dict(i=i,familia=fam,antes=antes[j,0],depois=depois[j,0],limpo=zero[0]))
            for l in range(1,13):
                bandas.append(dict(i=i,familia=fam,ell=V.BORDAS[(l-1)%6],
                                   tipo="auto" if l<=6 else "cross",antes=antes[j,l],
                                   depois=depois[j,l],limpo=zero[l]))
    df = pd.DataFrame(linhas)
    df.to_csv(destino/"ceus.csv",index=False)
    pd.DataFrame(bandas).to_csv(destino/"bandas.csv",index=False)
    sigma = df[df.familia=="limpo"].limpo.std()
    print("Deslocamento pareado na reserva",np.mean(corrigido[:,0]-y0[nt:,0])/sigma)
    print("Viés absoluto com sinal em sigma_ref")
    print((df.groupby("familia")[["antes","depois"]].mean()-1)/sigma)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nome",default="a100")
    p.add_argument("--ns",type=int,choices=[64,256],default=256)
    p.add_argument("--pares",type=int,default=1536)
    a = p.parse_args()
    if not a.nome.isidentifier() or a.pares%32 or not 64<=a.pares<=1536:
        p.error("Escolha nome simples e 64 a 1536 pares em blocos de 32")
    executar(OUT/a.nome/f"ns{a.ns}",a.pares)
