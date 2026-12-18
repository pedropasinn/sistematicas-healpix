"""Reconstrói o pacote a partir dos insumos de c14_preparar, inclusive fora da pasta original."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
import shutil

root=Path(__file__).resolve().parents[1]
out=root/"saidas/c14"
p=out/"pacote"


def main():
    hashes=root/"src/fnl/congelado14.sha256"
    for row in hashes.read_text().splitlines():
        h,k=row.split()
        assert hashlib.sha256((root/k).read_bytes()).hexdigest()==h
    assert (p/"insumos.npz").is_file()
    for src,dest in [(hashes,out/"congelado.sha256"),(root/"scripts/c14_lote.py",p/"c14_lote.py"),
                     (root/"src/fnl/LEIA-ME14.md",p/"LEIA-ME.md"),
                     (root/"src/fnl/plano14.json",out/"plano.json"),
                     (root/"src/fnl/plano14.json",p/"plano.json")]:
        if not dest.exists():
            shutil.copyfile(src,dest)
        assert src.read_bytes()==dest.read_bytes()
    arq=out/"c14_colab.zip"
    arquivos=["plano.json","insumos.npz","LEIA-ME.md","c14_lote.py"]
    if not arq.exists():
        with ZipFile(arq,"w",compression=ZIP_DEFLATED,compresslevel=2) as z:
            for nome in arquivos:
                z.write(p/nome,nome)
    with ZipFile(arq) as z:
        for nome in arquivos:
            assert z.read(nome)==(p/nome).read_bytes()


if __name__=="__main__":
    main()
