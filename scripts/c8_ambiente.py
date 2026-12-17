"""Raiz e caches locais da rodada 8."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode = True
OUT = ROOT/'saidas/c8'
CACHE = OUT/'cache'
CACHE.mkdir(exist_ok=True,parents=True)
for key in ('TMPDIR','TEMP','TMP','XDG_CACHE_HOME','MPLCONFIGDIR','CUDA_CACHE_PATH'):
    os.environ[key] = str(CACHE)
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['MPLBACKEND'] = 'Agg'
