from c10_ambiente import OUT
from src.transferencia.lote import ler, reconstruir

if __name__=="__main__":
    reg, _, estat = ler()
    print(len(reg),estat,flush=True)
    reconstruir(OUT,reg)
