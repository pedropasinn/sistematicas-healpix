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
    a = h[["rms","linear16","proprio_outro","ep_proprio_outro","desloc","ep_desloc","vies","ep_vies","sigma"]].copy()
    np.testing.assert_allclose(h.oraculo+h.outro_oraculo+h.proprio_outro,h.desloc,atol=1.e-9)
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
        a["ep_vies_I"] = i.groupby("familia").depois.sem()/sig
        a["efeito_I"] = a.vies_I-a.vies
        a["ep_efeito_I"] = ((i.depois-i.antes)/sig).groupby(i.familia).sem()
        np.testing.assert_allclose(a.vies,(i.groupby("familia").antes.mean().reindex(a.index)-1)/sig,atol=1.e-8)
        if n==50:
            base = pd.read_csv(C7/"cf5_corrigidos.csv")
            base = base[base.familia.isin(FAM)].copy()
            pares = i.merge(base,on=["i","familia"],suffixes=("_256","_64"),validate="one_to_one")
            assert len(pares)==n*6
            for k in ("antes","depois"):
                dif = (pares[k+"_256"]-pares.limpo)-(pares[k+"_64"]-pares.referencia)
                a["dif_bruta_"+k] = dif.groupby(pares.familia).mean()
                a["ep_dif_bruta_"+k] = dif.groupby(pares.familia).sem()
            w = np.random.default_rng(130122).multinomial(n,np.full(n,1/n),10000)/n
            resultados = []
            for label,df,ref in (("cpu64",base,"referencia"),("gpu256",i,"limpo")):
                for k in ("antes","depois"):
                    alvo = df.pivot(index="i",columns="familia",values=k)[list(FAM[1:5])].to_numpy()
                    zero = df[df.familia=="limpo"].sort_values("i")[ref].to_numpy()
                    for obs,valor in (("vies",alvo-1),("delta",alvo-zero[:,None])):
                        t = valor/zero.std(ddof=1)
                        centro = t.mean(0)
                        meia = np.quantile(abs(w@t-centro).max(1),.95)
                        resultados.append(dict(execucao=label,etapa=k,observavel=obs,
                                               max_abs=abs(centro).max(),max95=abs(centro).max()+meia))
            pd.DataFrame(resultados).to_csv(destino/"limites.csv",index=False)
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


def texto(destino,placar):
    a = pd.read_csv(destino/"amplitude.csv")
    n = placar.get("n")
    titulo = f"CF5 em GPU, NSIDE {placar['ns']}"
    custo = f"F {placar['F']}/5, nulos {placar['potencia']}/4, A {placar['A']}/4"
    estado = f"Com I, A {placar['A_I']}/4 em {n} céus" if n else "I ainda não recebido"
    linha = f"| CF5 em GPU, C7 | NSIDE {placar['ns']} | {custo} | {estado} |"
    info = [f"### {titulo}", "",
            f"A configuração tem {placar['treino']:,} campos de treino e {placar['calibracao']} de limiar.".replace(",","."),
            "A comparação com a CPU em 64 inclui a mudança de resolução. O placar conta vitórias em RMS de F sobre a linear de 16 mapas, "
            "alterações menores em módulo nos nulos frente aos blocos 8 e famílias não aditivas com viés de A sob o limite pontual de 0,2.",
            "", "| Família | RMS CPU / GPU (%) | Próprio − outro CPU / GPU | Viés CPU / GPU | Com I CPU / GPU |",
            "|---|---:|---:|---:|---:|"]
    for r in a.itertuples():
        corrigido = f"{r.vies_I_cpu64:+.3f} / {r.vies_I:+.3f}" if n else "pendente"
        nome = dict(nao_linear="Não linear",nao_local="Halo").get(r.familia,r.familia.capitalize())
        info.append((f"| {nome} | {100*r.rms_cpu64:.3f} / {100*r.rms:.3f} | "
                     f"{r.troca_cpu64:+.3f} / {r.proprio_outro:+.3f} | "
                     f"{r.vies_cpu64:+.3f} / {r.vies:+.3f} | {corrigido} |").replace(".",","))
    links = [f"[{k}](../saidas/c13/{destino.name}/{k}.csv)" for k in
             (["amplitude","nulos","bandas"] if n else ["amplitude","nulos"])]
    if n==50:
        links.append(f"[limites](../saidas/c13/{destino.name}/limites.csv)")
    return linha,"\n".join(info+[""," · ".join(links)])


def atualizar(destino,placar):
    import re
    rel = RAIZ/"codex/RELATORIO-CODEX-13.md"
    original = rel.read_text()
    linha,secao = texto(destino,placar)
    atualizado,n = re.subn(r"(?m)^\| CF5 em GPU, C7 \|.*$",linha,original)
    assert n==1
    ini,fim = "<!-- GPU_INICIO -->","<!-- GPU_FIM -->"
    assert atualizado.count(ini)==atualizado.count(fim)==1
    antes,resto = atualizado.split(ini)
    depois = resto.split(fim)[1]
    rel.write_text(antes+ini+"\n"+secao+"\n"+fim+depois)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teste",action="store_true")
    parser.add_argument("--atualizar",action="store_true")
    args = parser.parse_args()
    if args.teste:
        p = comparar(C7/"teste/ns64",True)
        assert len(texto(OUT/"teste_leitura",p)[1].splitlines())>10
    else:
        pastas = [p.parent for p in (C7/"a100").rglob("config.json")]
        if not pastas:
            print("Nenhuma configuração de GPU recebida em",C7/"a100")
        for pasta in pastas:
            if all((pasta/f).exists() for f in ("resumo.csv","potencia.csv")):
                p = comparar(pasta)
                if args.atualizar and p["ns"]==256:
                    atualizar(OUT/"gpu256",p)
            else:
                print("Entrega parcial",pasta)
