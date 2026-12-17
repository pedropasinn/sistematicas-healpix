"""CF5 em 256. Execute na raiz persistente. Sem dependência de resultados do Codex 5."""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from c7_ambiente import OUT, RAIZ


def argumentos():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ns", type=int, choices=(64,256), default=256)
    p.add_argument("--dispositivo", choices=("cpu","cuda"), default="cuda")
    p.add_argument("--treino", type=int, default=1536)
    p.add_argument("--calibracao", type=int, default=384)
    p.add_argument("--ceus", type=int, choices=range(2,51), default=50)
    p.add_argument("--parar-apos", type=int, help="Interromper depois de salvar um bloco de treino")
    p.add_argument("--nome", default="a100")
    a = p.parse_args()
    if not a.nome.isidentifier() or any(i<32 or i%32 for i in (a.treino,a.calibracao)):
        p.error("Use nome simples e tamanhos positivos múltiplos de 32")
    return a


def treinar(a, pasta, t, r, q, base, g):
    arq = pasta/"checkpoint.npz"
    pronto, soma = 0, 0.
    if arq.exists():
        ck = C.carregar(arq)
        pronto, soma = int(ck["pronto"]), ck["momentos"]
    print("Campos de treino já usados", pronto, flush=True)
    def tensor(x):
        return torch.as_tensor(x, device=a.dispositivo, dtype=torch.float32)
    et, qt, bt, gt, escala = map(tensor, (r["e"], q, base, g, M.pesos_grupos()))
    nulos = torch.empty((a.treino+a.calibracao,len(q)), device=a.dispositivo)
    rng = np.random.default_rng(71001)
    for k, d in E.banco(t,r,pasta,len(nulos)):
        if pronto <= k < a.treino:
            soma = soma+M.lote(tensor(d),et,qt,bt,gt,escala,2,50000+k)
            if not np.isfinite(soma).all():
                raise ArithmeticError("Momentos inválidos")
            E.gravar(arq, pronto=k+len(d), momentos=soma)
            if a.parar_apos and k+len(d)>=a.parar_apos:
                return None
        # Mesmo fluxo de nulos do teste em 64. Poisson do aumento em M.lote usa CUDA.
        nulos[k:k+len(d)] = tensor(rng.poisson((1+d)*r["e"]))
    def projetar(d):
        if a.dispositivo == "cpu":
            return C.contexto(nulos.numpy(),d)
        dv = torch.as_tensor(d,dtype=torch.float64,device="cuda")
        u = torch.cat([b.double()@dv for b in nulos.split(64)]).cpu().numpy()
        return u[:,1:]/u[:,:1]
    aj = C.cruzado(r,q,projetar,soma[1::2]/(2*a.treino),5,nt=a.treino)
    for j, (idx, d, m) in enumerate(aj):
        E.gravar(pasta/f"parte{j}.npz", idx=idx, d=d, **m)
    E.gravar(pasta/"base.npz", hpix=r["hpix"], w=r["e"]/r["e"].sum(), q=q)
    return aj


def fatores_validacao(t):
    # Só para regenerar as injeções de C1, depois de congelar o treino.
    from src import dados, mocks
    import fitsio
    d = dados.carregar_tabela(bin=1)
    gaia = fitsio.read(dados.ESTRELAS)
    mapa = np.empty(12*64**2)
    mapa[gaia["HPXPIXEL"]] = gaia["STARDENS"]
    local, halo = mocks.mapas_estelares(t["hpix"],256,mapa)
    col = [t["s"][:,t["nomes"].index(k)] for k in ("GALDEPTH_Z","PSFSIZE_Z","EBV")]
    return mocks.contaminacoes(d["n"],t["fpix"],t["s"],*col,local,halo,
                               mocks.norte_dr9(t["hpix"]))[0]


def validar(a, pasta, t, r, q, aj):
    from src import mocks, metodos, vazamento as V
    from src.simtreino import medidas as B
    from c7_contexto import matriz, troca
    w = r["e"]/r["e"].sum()
    tr = r["e"]**2@B.variancias(t,r)
    dobra = V.dobras(r,8)
    fatores = fatores_validacao(t)
    # Guardar por céu para retomar inclusive se a sessão cair durante a validação.
    fams = V.FAMILIAS[1:]
    for i in range(a.ceus):
        arq = pasta/f"validacao_{i:02d}.npz"
        if arq.exists():
            continue
        mock = mocks.simular(t["hpix"],t["fpix"],256,E.NBAR,t["cg"],fatores,i)
        linhas, espectros, dados = [], [], {}
        for fam in (V.FAMILIAS if i<10 else fams):
            if fam=="gauss":
                d, n = V.gaussiano(dict(t,n=np.array([E.NBAR*t["fpix"].sum()])), i)
            else:
                d, n = mock["delta"].astype(float), mock["n_"+fam]
            v, n = V.contraste(r["media"](d),r["fpix"]), r["soma"](n)
            f = r["media"](mock["F_"+fam].astype(float)) if fam in fatores else np.ones_like(w)
            p, ativo = C.aplicar(n[None,:], q, w, aj)
            lin = metodos.ajustar_linear(n,r["fpix"],r["s"])(r["s"])
            lin = metodos.normalizar(lin,r["fpix"])
            dados[fam+"_n"], dados[fam+"_p"] = n.astype(np.int32), p[0]
            linhas.append([np.sqrt(w@(p[0]/f-1)**2), np.sqrt(w@(lin/f-1)**2),
                           B.amplitude(n,r["e"],f,tr), ativo[0]])
            if fam in ("limpo","gauss"):
                _, medir = B.espectros(r,v)
                bloco = V.prever(r,n,"linear",dobra,False)
                espectros.append([medir(n,z) for z in (np.ones_like(w), bloco, p[0])])
        E.gravar(arq, linhas=linhas[-len(fams):], espectros=espectros, **dados)
        print("Validado",i+1,flush=True)

    def ler(i, chave):
        with np.load(pasta/f"validacao_{i:02d}.npz") as z:
            return z[chave]
    lotes = np.array([ler(i,"linhas") for i in range(a.ceus)])
    ref = lotes[:,0,2]
    saida = []
    for j, fam in enumerate(fams):
        n, p = [np.stack([ler(i,fam+k) for i in range(a.ceus)]).astype(float) for k in ("_n","_p")]
        mat = matriz(n,p,r["e"],tr)
        row = troca(mat, lotes[:,j,2], ref)
        saida.append(dict(familia=fam, rms=lotes[:,j,0].mean(), linear16=lotes[:,j,1].mean(),
                          ativo=lotes[:,j,3].mean(), sigma=ref.std(ddof=1), **row))
    tab = pd.DataFrame(saida)
    tab.to_csv(pasta/"resumo.csv",index=False)
    print(tab.to_string(index=False))
    pot = []
    for fam, n, j in (("gauss",min(10,a.ceus),0),("limpo",a.ceus,-1)):
        z = np.stack([ler(i,"espectros")[j] for i in range(n)])
        for k, nome in enumerate(("bloco8","cf5"),1):
            for b, tipo in enumerate(("auto","cross")):
                perda, ep = V.razao_medias(z[:,0,b]-z[:,k,b],z[:,0,b])
                for l, y, erro in zip(V.BORDAS,perda,ep):
                    pot.append(dict(familia=fam,metodo=nome,tipo=tipo,ell=l,perda=y,ep=erro))
    pd.DataFrame(pot).to_csv(pasta/"potencia.csv",index=False)


if __name__ == "__main__":
    a = argumentos()
    falta = [k for k in ("healpy","numpy","fitsio","scipy","camb","pandas","torch")
             if importlib.util.find_spec(k) is None]
    if falta:
        subprocess.run([sys.executable,"-m","pip","install","-q",*falta],check=True)
    import numpy as np
    import pandas as pd
    import torch
    from src.simtreino import contexto as C, entrada as E, modelo as M
    if a.dispositivo=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("Selecione ambiente GPU ou use --dispositivo cpu --ns 64")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    pasta = OUT/a.nome/f"ns{a.ns}"
    pasta.mkdir(parents=True,exist_ok=True)
    t,r = E.entrada(OUT,a.ns)
    q, base, g = M.dicionario(t,r)
    fontes = sorted((RAIZ/"src/simtreino").glob("*.py"))+[Path(__file__),RAIZ/"scripts/c7_contexto.py",
                RAIZ/"src/mocks.py",RAIZ/"src/vazamento.py"]
    cfg = dict(ns=a.ns, treino=a.treino, calibracao=a.calibracao, dispositivo=a.dispositivo,
               hash=E.assinatura(q,base,g,r["e"],t["cg"],r["hpix"]),
               codigo=E.assinatura(*[x.read_bytes() for x in fontes]), torch=str(torch.__version__),
               numpy=np.__version__)
    ficha = pasta/"config.json"
    if ficha.exists() and json.loads(ficha.read_text())!=cfg:
        raise ValueError("Assinatura diferente. Escolha outro --nome.")
    ficha.write_text(json.dumps(cfg,indent=2))
    if (pasta/"base.npz").exists():
        aj = []
        for j in range(5):
            m = C.carregar(pasta/f"parte{j}.npz")
            aj.append((m.pop("idx"),m.pop("d"),m))
    else:
        aj = treinar(a,pasta,t,r,q,base,g)
    if aj is not None:
        validar(a,pasta,t,r,q,aj)
