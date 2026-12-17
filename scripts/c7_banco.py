"""Campos novos e independentes para a etapa I."""
from c7_ambiente import OUT
from src.simtreino import entrada as E

if __name__ == "__main__":
    E.INICIO = 30000
    t, r = E.entrada(OUT, 64)
    for _ in E.banco(t, r, OUT, 1536):
        pass
