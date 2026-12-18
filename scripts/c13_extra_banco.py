"""Reserva exclusiva da verificação exploratória de concordância."""
from c13_ambiente import OUT
from src.simtreino import entrada as E

if __name__=="__main__":
    E.INICIO = 46000
    t,r = E.entrada(OUT,64)
    for _ in E.banco(t,r,OUT,256):
        pass
