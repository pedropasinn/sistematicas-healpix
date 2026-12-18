"""Pacote autocontido em código, com geometria pública fixa do lote."""
from c13_ambiente import OUT,RAIZ
from zipfile import ZipFile, ZIP_DEFLATED

arquivos = ["scripts/c13_ambiente.py","scripts/c13_colab.py","src/transferencia/lote.py",
            "src/simtreino/entrada.py","saidas/mocks/bin1/geometria.npz"]
arquivos += ["src/"+n+".py" for n in ("mocks","dados","vazamento","metodos","espectro","dobras")]
with ZipFile(OUT/"c13_colab.zip","w",ZIP_DEFLATED) as z:
    for nome in arquivos:
        z.write(RAIZ/nome,nome)
    z.writestr("LEIA-ME.md","""# Transporte pareado em 1280 novos céus

Extraia em diretório próprio. Reaproveite dados/lrg_xcorr se disponíveis.
O script também pode baixar os mapas públicos ausentes para saidas/c13/desi.
Use CPU, com um processo por núcleo disponível e cerca de 1 GB livre por processo.

```
pip install healpy fitsio camb
python -B scripts/c13_colab.py --procs 2
```

Retomável por semente. Para dividir use --inicio 210 --ceus 640 e
--inicio 850 --ceus 640 em sessões diferentes. Devolver somente
saidas/c13/quadratica/q_00210.npz até q_01489.npz. As três famílias
permanecem juntas em cada arquivo. Não reutilize saídas de outra versão.
""")
