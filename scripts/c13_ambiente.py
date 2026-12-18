"""Importar antes das bibliotecas numéricas, inclusive no Colab."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
OUT = RAIZ / "saidas/c13"
CACHE = OUT / "cache"
CACHE.mkdir(exist_ok=True, parents=True)
for k in ("TMPDIR", "TEMP", "TMP", "MPLCONFIGDIR", "XDG_CACHE_HOME", "TORCH_HOME",
          "CUDA_CACHE_PATH", "TRITON_CACHE_DIR"):
    os.environ[k] = str(CACHE)
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "2"
os.environ["MPLBACKEND"] = "Agg"
