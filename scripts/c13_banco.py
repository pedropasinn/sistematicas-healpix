"""Campos novos e independentes para a etapa I."""
from c13_ambiente import OUT
from src.simtreino import entrada as E

if __name__ == "__main__":
    E.INICIO = 43000
    t, r = E.entrada(OUT, 64)
    for _ in E.banco(t, r, OUT, 2048):
        pass
