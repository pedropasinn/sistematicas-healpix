"""Reaplicar protocolo de C10 ao lote fechado, sem escrever em saídas antigas."""
from c13_ambiente import OUT, RAIZ
import sys

# A importação de c10_ambiente criaria diretórios da rodada anterior.
sys.modules["c10_ambiente"] = sys.modules["c13_ambiente"]
import c10_lote
from src.transferencia.lote import ler, reconstruir

if __name__ == "__main__":
    pasta = OUT/"lote"
    pasta.mkdir(exist_ok=True)
    c10_lote.OUT = pasta
    reconstruir(pasta,ler()[0])
    c10_lote.executar()
