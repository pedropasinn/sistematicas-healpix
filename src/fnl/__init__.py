"""Pipeline C9. Executar com PYTHONPATH na raiz."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"saidas/c9"
OUT.mkdir(exist_ok=True,parents=True)
B = np.array([2.,2.1,2.2,2.3])
P = 1.
F = (0,25,-25)
NS = (32,64)
EDGES = np.array([2,5,8,12,18,27,40,64])
PAIRS = np.array(np.triu_indices(4)).T
FAMILIAS = ("limpo","linear","nao_linear","nao_local","degrau","aditiva","seeing","celulas")
METODOS = ("bruto","p16","p18","c16","c18","peso16","peso18")
CAL = range(39000,39256)
VAL = range(29000,29100)
