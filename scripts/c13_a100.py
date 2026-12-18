"""Comparar a entrega externa de CF5 com C7 em CPU sem reexecutar o treino."""
from c13_ambiente import OUT, RAIZ
import argparse
import json
import numpy as np
import pandas as pd
from src.vazamento import razao_medias

C7 = RAIZ/"saidas/c7"
FAM = ("limpo","linear","nao_linear","nao_local","degrau","aditiva")


def comparar(pasta,teste=False):
    cfg = json.loads((pasta/"config.json").read_text())
    if not teste and cfg["dispositivo"]!="cuda":
        raise ValueError("A configuração não identifica execução em CUDA")
    cpu = pd.read_csv(C7/"cf5_resumo.csv").set_index("familia")
    cpu_i = pd.read_csv(C7/"cf5_resposta.csv").set_index("familia")
    cpu_b = pd.read_csv(C7/"cf5_transferencia.csv").set_index(["familia","ell","tipo"])
    h = pd.read_csv(pasta/"resumo.csv").set_index("familia")
    p = pd.read_csv(pasta/"potencia.csv")
    assert set(h.index)==set(FAM) and len(h)==len(FAM)
    a = h[["rms","linear16","proprio_outro","ep_proprio_outro","vies","sigma"]].copy()
    a["rms_cpu64"] = cpu.rms
    a["troca_cpu64"] = cpu.proprio_outro
    a["vies_cpu64"] = cpu.vies
    a["vies_I_cpu64"] = cpu_i.vies_depois
    col = ["familia","ell","tipo"]
    v = p[p.ell.isin([2,80])].pivot(index=col,columns="metodo",values="perda")
    assert len(v)==8
    v["cpu64"] = pd.read_csv(C7/"nulos.csv").query("metodo=='cf5'").set_index(col).perda
    pot = v.xs("auto",level="tipo")
    dados = [dict(ns=cfg["ns"],treino=cfg["treino"],calibracao=cfg["calibracao"],
                  F=int((a.rms<a.linear16).drop("limpo").sum()),
                  potencia=int((pot.cf5.abs()<pot.bloco8.abs()).sum()),
                  A=int((a.vies.abs()<.2).drop(["limpo","aditiva"]).sum()))]
    destino = OUT/("teste_leitura" if teste else f"gpu{cfg['ns']}")
    destino.mkdir(exist_ok=True)
    if (pasta/"I/ceus.csv").exists() and (pasta/"I/bandas.csv").exists():
        i = pd.read_csv(pasta/"I/ceus.csv")
        b = pd.read_csv(pasta/"I/bandas.csv")
        assert not i.duplicated(["i","familia"]).any()
        assert not b.duplicated(["i",*col]).any()
        n = i.i.nunique()
        assert set(i.i)==set(range(n)) and len(i)==6*n and len(b)==72*n
        assert set(i.familia)==set(FAM)
        sig = i.query("familia=='limpo'").limpo.std()
        np.testing.assert_allclose(a.sigma,sig)
        a["vies_I"] = (i.groupby("familia").depois.mean()-1)/sig
        i["delta"] = (i.depois-i.limpo)/sig
        a["delta_I"] = i.groupby("familia").delta.mean()
        a["ep_delta_I"] = i.groupby("familia").delta.sem()
        np.testing.assert_allclose(a.vies,(i.groupby("familia").antes.mean().reindex(a.index)-1)/sig,atol=1.e-8)
        dados[0].update(n=n,A_I=int((a.vies_I.abs()<.2).drop(["limpo","aditiva"]).sum()))
        linhas = []
        for key,g in b.groupby(col):
            row = dict(zip(col,key))
            for lab in ("antes","depois"):
                row[lab],row["ep_"+lab] = razao_medias(g[lab].to_numpy(),g.limpo.to_numpy())
                row[lab+"_cpu64"] = cpu_b.loc[key,lab]
            linhas.append(row)
        pd.DataFrame(linhas).to_csv(destino/"bandas.csv",index=False)
    a.to_csv(destino/"amplitude.csv")
    v.to_csv(destino/"nulos.csv")
    pd.DataFrame(dados).to_csv(destino/"placar.csv",index=False)
    print(destino,dados,flush=True)
    return dados[0]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teste",action="store_true")
    args = parser.parse_args()
    if args.teste:
        comparar(C7/"teste/ns64",True)
    else:
        pastas = [p.parent for p in (C7/"a100").rglob("config.json")]
        if not pastas:
            print("Nenhuma configuração de GPU recebida em",C7/"a100")
        for pasta in pastas:
            if all((pasta/f).exists() for f in ("resumo.csv","potencia.csv")):
                comparar(pasta)
            else:
                print("Entrega parcial",pasta)
