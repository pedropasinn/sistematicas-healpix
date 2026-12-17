"""Treino retomável. Colab A100: python -B scripts/c5_treinar_colab.py
CPU local: python -B scripts/c5_treinar_colab.py --ns 64 --dispositivo cpu
"""
import argparse
import importlib.util
import json
import subprocess
import sys

from c5_ambiente import OUT, RAIZ


def dependencias():
    faltam = [k for k in ("healpy", "fitsio", "camb", "numpy", "scipy", "torch")
              if importlib.util.find_spec(k) is None]
    if faltam:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *faltam], check=True)


def treinar(args):
    import numpy as np
    import torch
    from src.simtreino import entrada as E, modelo as M

    dev = args.dispositivo
    if dev == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Selecione uma sessão GPU no Colab ou use --ns 64 --dispositivo cpu")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    pasta = OUT/args.nome/f"ns{args.ns}"
    pasta.mkdir(parents=True, exist_ok=True)
    t, r = E.entrada(OUT, args.ns)
    q, base, g = M.dicionario(t, r)
    e = r["e"]
    codigo = [RAIZ/"src/simtreino"/k for k in ("entrada.py", "modelo.py")]
    codigo += [RAIZ/"scripts/c5_treinar_colab.py", RAIZ/"src/mocks.py"]
    config = dict(ns=args.ns, treino=args.treino, calibracao=args.calibracao,
                  repeticoes=args.repeticoes, inicio=E.INICIO, dispositivo=dev,
                  torch=str(torch.__version__), numpy=np.__version__,
                  hash=E.assinatura(e, q, base, g, t["cg"], r["hpix"]),
                  codigo=E.assinatura(*[p.read_bytes() for p in codigo]))
    ficha = pasta/"config.json"
    if ficha.exists() and json.loads(ficha.read_text()) != config:
        raise ValueError("Treino incompatível com a pasta. Use um novo --nome")
    ficha.write_text(json.dumps(config, indent=2))
    ckpt = pasta/"checkpoint.npz"
    pronto, soma = 0, 0.
    if ckpt.exists():
        with np.load(ckpt) as z:
            pronto, soma = int(z["pronto"]), z["momentos"]
    print(config, "checkpoint", pronto, "base", q.shape, flush=True)
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=dev)
    et, qt, bt, gt, escala = map(tensor, (e, q, base, g, M.pesos_grupos()))
    calibrar = []
    for k, d in E.banco(t, r, OUT, args.treino+args.calibracao):
        if k < pronto:
            continue
        if k < args.treino:
            soma = soma + M.lote(tensor(d), et, qt, bt, gt, escala, args.repeticoes, 50000+k)
            if not np.isfinite(soma).all():
                raise ArithmeticError("Estatísticas não finitas")
            E.gravar(ckpt, pronto=k+len(d), momentos=soma)
            if args.parar_apos and k+len(d) >= args.parar_apos:
                return
        else:
            rng = torch.Generator(device=dev).manual_seed(90000+k)
            n = torch.poisson(et*(1+tensor(d)), generator=rng)
            calibrar.append(n.cpu().numpy().astype(float))
    n = np.vstack(calibrar)
    w = e/e.sum()
    c = (n/n.sum(1, keepdims=True)-w)@q
    E.gravar(pasta/"contexto.npz", q=q, w=w, hpix=r["hpix"])
    for nome, idx in (("estreito", [0]), ("largo", list(range(len(M.GRUPOS))))):
        mod = M.ajustar(soma, args.treino, args.repeticoes, idx)
        escore = M.evidencia(c, mod)[1]
        limiar = max(0., float(np.quantile(escore, .99, method="higher")))
        E.gravar(pasta/(nome+".npz"), **mod, limiar=limiar, calibracao=escore)
        print(nome, "limiar", limiar, "ativos na calibração", (escore > limiar).sum(),
              "de", len(n), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ns", type=int, default=256, choices=[64, 256])
    p.add_argument("--dispositivo", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--treino", type=int, default=1536)
    p.add_argument("--calibracao", type=int, default=384)
    p.add_argument("--repeticoes", type=int, default=2)
    p.add_argument("--nome", default="principal")
    p.add_argument("--parar-apos", type=int, help="Interromper após salvar um bloco de treino")
    a = p.parse_args()
    if any(n < 32 or n % 32 for n in (a.treino, a.calibracao)) or a.repeticoes < 1:
        p.error("Tamanhos positivos em blocos de 32 e ao menos uma repetição")
    if not a.nome.isidentifier():
        p.error("Use um identificador simples para --nome")
    dependencias()
    treinar(a)
