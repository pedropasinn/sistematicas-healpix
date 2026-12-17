"""Executa o gerador original de C1. Não escreve nas pastas padrão de C1."""
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os

out = Path("saidas/c9")
out.mkdir(exist_ok=True,parents=True)


def gerar(f):
    # O gerador rejeita arquivos parciais de processos interrompidos.
    for incompleto in (out/f"nativo_{f}").glob("mock_*.parcial.npz"):
        (out/"cache").mkdir(exist_ok=True)
        incompleto.replace(out/"cache"/f"{f}_{incompleto.name}")
    cmd = [sys.executable,"-B","scripts/gerar_mocks.py","--fnl",str(f),"--b","2",
           "--inicio","29000","--quantidade","100","--saida",str(out/f"nativo_{f}"),
           "--figuras",str(out/f"figuras/nativo_{f}")]
    with (out/f"nativo_{f}.log").open("w") as log:
        subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT,
                       env=dict(os.environ,PYTHONUNBUFFERED="1"))
    print("completo", f, flush=True)


if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(gerar,[0,25,-25]))
