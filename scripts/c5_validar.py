"""Teste fixo nas sementes 0–49. Precisa dos mocks da rodada 1."""
import argparse

from c5_ambiente import OUT
from src.simtreino.entrada import entrada
from src.simtreino.medidas import avaliar


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ns", type=int, choices=[64, 256], default=64)
    p.add_argument("--nome", default="principal")
    a = p.parse_args()
    if not a.nome.isidentifier():
        p.error("Nome inválido")
    pasta = OUT/a.nome/f"ns{a.ns}"
    t, r = entrada(OUT, a.ns)
    avaliar(t, r, pasta, 50)
