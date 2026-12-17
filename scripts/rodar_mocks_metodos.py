"""Roda os métodos de referência em muitos céus simulados (feito para o Colab).

Para cada céu, família de contaminação, método e geometria de dobras grava um JSON com:
  cl_mit    pseudo-C_ℓ (menos ruído) do mapa corrigido por 1/F̂
  cl_limpo  o mesmo para a versão limpa pareada (mesma δ), sem correção — a referência L
  cl_oraculo  corrigindo pela F verdadeira (limite da estratégia)
  chi2      χ² de densidade contra os mapas, depois da correção
  erro_F    rms ponderado de F̂/F_verdadeiro − 1
Os arquivos já existentes são pulados, então repetir o comando retoma.

Uso: python scripts/rodar_mocks_metodos.py --pastas 'saidas/mocks/colab_*' --max 300 --procs 8
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

BORDAS = np.array([2, 4, 6, 8, 10, 15, 20, 30, 50, 80, 130, 200, 300])
G = {}


def iniciar(threads):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    from src.dados import carregar_tabela
    t = carregar_tabela(bin=1)
    G.update(t=t, threads=threads)


def cl_binado(n, fpix, peso):
    from src import espectro as E
    t = G["t"]
    d = E.sobredensidade(n, fpix, peso=peso)
    cl = E.pseudo_cl(t["nside"], t["hpix"], d, fpix, lmax=300) - E.ruido_poisson(n, fpix, t["nside"], peso=peso)
    return E.binar(cl, BORDAS)[1].tolist()


def tarefa(args):
    arq, familia, metodo, geom, saida = args
    destino = Path(saida) / f"{Path(arq).parent.name}_{Path(arq).stem}_{familia}_{metodo}_{geom}.json"
    if destino.exists():
        return 0
    from src import espectro as E
    from src import metodos as M
    from src.dobras import aleatorias, blocos
    t = G["t"]
    fpix, s, hpix = t["fpix"], t["s"], t["hpix"]
    z = np.load(arq)
    semente = int(Path(arq).stem.split("_")[1])
    n = z["n_limpo"] if familia == "limpo" else z[f"n_{familia}"]
    Fv = np.ones(len(n)) if familia == "limpo" else z[f"F_{familia}"].astype(float)
    if geom == "aleatorias":
        dob = aleatorias(hpix, 5, semente)
    else:
        dob = blocos(hpix, int(geom.split("_")[1]), 5, semente)
        dob = dob[0] if isinstance(dob, tuple) else dob
    t0 = time.time()
    opc = dict(sementes=(0,))
    if metodo == "boost":
        opc["num_threads"] = G["threads"]
    if metodo == "rede":                         # as 5 dobras juntas (rápido na GPU)
        F = M.prever_rede_lote(n, fpix, s, dob, semente=0)
    else:
        F = M.prever_fora_da_dobra(metodo, n, fpix, s, dob, **opc)
    w = 1.0 / F
    out = dict(arquivo=arq, familia=familia, metodo=metodo, geom=geom, segundos=round(time.time() - t0, 1),
               cl_mit=cl_binado(n, fpix, w), cl_limpo=cl_binado(z["n_limpo"], fpix, None),
               cl_oraculo=cl_binado(n, fpix, 1.0 / M.normalizar(Fv, fpix)),
               chi2=float(E.chi2_densidade(n, fpix, s, peso=w)[0]),
               erro_F=float(np.sqrt(np.sum(fpix * (F / M.normalizar(Fv, fpix) - 1) ** 2) / np.sum(fpix))))
    destino.write_text(json.dumps(out))
    return 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pastas", default="saidas/mocks/colab_*")
    p.add_argument("--max", type=int, default=300)
    p.add_argument("--familias", default="limpo,nao_linear,nao_local,degrau")
    p.add_argument("--metodos", default="linear,quadratica,boost")
    p.add_argument("--geometrias", default="aleatorias,blocos_8")
    p.add_argument("--procs", type=int, default=8)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--saida", default="saidas/mocks_metodos")
    p.add_argument("--parte", default="0/1", help="fatia k/n das tarefas, para dividir entre máquinas")
    a = p.parse_args()
    Path(a.saida).mkdir(parents=True, exist_ok=True)
    arqs = sorted(f for pasta in sorted(glob.glob(a.pastas)) for f in glob.glob(f"{pasta}/mock_*.npz"))[: a.max]
    tarefas = [(f, fam, m, g, a.saida) for f in arqs for fam in a.familias.split(",")
               for m in a.metodos.split(",") for g in a.geometrias.split(",")]
    custo = lambda t: (t[2] == "boost") * (10 if t[3] == "aleatorias" else 1)
    tarefas.sort(key=custo)                     # baratas primeiro
    k, nfat = map(int, a.parte.split("/"))
    caras = [t for t in tarefas if custo(t) >= 10]
    tarefas = [t for t in tarefas if custo(t) < 10] if k == 0 else []
    tarefas += caras[k::nfat]                   # as caras são divididas entre as fatias
    print(f"{len(arqs)} céus, {len(tarefas)} tarefas", flush=True)
    feitas = 0
    with Pool(a.procs, initializer=iniciar, initargs=(a.threads,)) as pool:
        for r in pool.imap_unordered(tarefa, tarefas, chunksize=1):
            feitas += 1
            if feitas % 20 == 0:
                print(f"{feitas}/{len(tarefas)}", flush=True)
    print("fim", flush=True)
