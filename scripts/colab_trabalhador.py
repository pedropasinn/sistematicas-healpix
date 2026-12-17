"""Trabalhador do Colab: prepara a sessão, gera os céus pela semente e roda a sua fatia do lote.

Rodar dentro de /content/proj (com o código já extraído):
  python scripts/colab_trabalhador.py --parte 2/6 --ceus 160
É idempotente: dados, pacotes, céus e resultados já existentes são pulados.
"""
import argparse
import os
import signal
import subprocess
import sys
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
URL = "https://data.desi.lbl.gov/public/papers/c3/lrg_xcorr_2023/v1/misc/"
MAPAS = ["imaging_systematics_maps_and_weights_256.fits", "pixweight-dr7.1-0.22.0_stardens_64_ring.fits",
         "hp_in_des_256_ring.fits.gz"]


def preparar():
    misc = RAIZ / "dados/lrg_xcorr/misc"
    misc.mkdir(parents=True, exist_ok=True)
    for m in MAPAS:
        if not (misc / m).exists():
            urllib.request.urlretrieve(URL + m, misc / (m + ".parcial"))
            (misc / (m + ".parcial")).rename(misc / m)
    try:
        import healpy, camb, fitsio, lightgbm, pygam  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", "healpy", "camb", "fitsio", "lightgbm", "pygam"],
                       check=True)


def parar_anteriores():
    eu = os.getpid()
    for p in Path("/proc").iterdir():
        if p.name.isdigit() and int(p.name) != eu:
            try:
                cmd = (p / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            if any(c.endswith((b"rodar_mocks_metodos.py", b"gerar_mocks.py")) for c in cmd[1:3]):
                if True:
                    os.kill(int(p.name), signal.SIGTERM)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--parte", required=True)
    a.add_argument("--ceus", type=int, default=160)
    a.add_argument("--procs", type=int, default=os.cpu_count())
    a.add_argument("--metodos", default="linear,quadratica,boost")
    a.add_argument("--familias", default="limpo,nao_linear,nao_local")
    a = a.parse_args()
    os.chdir(RAIZ)
    parar_anteriores()
    preparar()
    pasta = RAIZ / "saidas/mocks/lote"
    feitos = len(list(pasta.glob("mock_*.npz")))
    if feitos < a.ceus:
        if (pasta / "meta.json").exists() and feitos == 0:
            (pasta / "meta.json").unlink()
        subprocess.run([sys.executable, "scripts/gerar_mocks.py", "--inicio", "50", "--quantidade", str(a.ceus),
                        "--b", "2", "--fnl", "0", "--saida", str(pasta), "--figuras", "saidas/figuras/mocks/lote"],
                       check=True, env={**os.environ, "OMP_NUM_THREADS": str(a.procs)})
    subprocess.run([sys.executable, "scripts/rodar_mocks_metodos.py", "--pastas", str(pasta), "--max", str(a.ceus),
                    "--familias", a.familias, "--metodos", a.metodos, "--geometrias", "aleatorias,blocos_8",
                    "--procs", str(a.procs), "--threads", "1", "--parte", a.parte],
                   check=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
    print("TRABALHADOR CONCLUÍDO", flush=True)
