"""Da raiz no Linux ou Colab montado: python -B scripts/c9_pipeline.py [--jobs 3]."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"saidas/c9"
cache=OUT/"cache"
cache.mkdir(exist_ok=True,parents=True)
env=dict(os.environ,PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1",
         OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",
         TMPDIR=str(cache),XDG_CACHE_HOME=str(cache),MPLCONFIGDIR=str(cache),MPLBACKEND="Agg")


def run(nome,*args,log=None):
    with (OUT/((log or nome)+".log")).open("a") as out:
        subprocess.run([sys.executable,"-B",f"scripts/c9_{nome}.py",*map(str,args)],cwd=ROOT,
                       env=env,check=True,stdout=out,stderr=subprocess.STDOUT)


def parte(j):
    part=("--partes",jobs,"--parte",j)
    for lote in ("cal","teste"):
        run("ceus","--lote",lote,*part,log=f"{lote}{j}")
        run("bandas","--lote",lote,*part,log=f"bandas_{lote}{j}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs",type=int,choices=range(1,5),default=3)
    modo=p.add_mutually_exclusive_group()
    modo.add_argument("--somente-lote",action="store_true")
    modo.add_argument("--somente-analise",action="store_true")
    args=p.parse_args()
    jobs=args.jobs
    plano=(ROOT/"src/fnl/plano.json").read_bytes()
    if not (OUT/"plano.json").exists():
        (OUT/"plano.json").write_bytes(plano)
    if json.loads((OUT/"plano.json").read_bytes())!=json.loads(plano):
        raise ValueError("A configuração existente diverge do plano congelado")
    def pronto(f):
        meta=OUT/f"nativo_{f}/meta.json"
        return (meta.exists() and json.loads(meta.read_text())["completo"] and
                all((meta.parent/f"mock_{i}.npz").is_file() for i in range(29000,29100)))
    if not args.somente_analise:
        if not all(pronto(f) for f in (0,25,-25)):
            run("nativos")
        if not all((OUT/f"teoria_{f}.npz").exists() for f in (0,25,-25)):
            run("teoria")
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(parte,range(jobs)))
    if not args.somente_lote:
        run("inferir")
        run("resumo")
        run("bandas","--lote","dados",log="dados_bandas")
        run("inferir","--dados",log="dados_inferencia")
        run("residuos")
        run("figuras")
        run("testes")
