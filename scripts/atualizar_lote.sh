#!/bin/bash
# Baixa os resultados das sessões do Colab e reagrega (saidas/lote/). Uso: scripts/atualizar_lote.sh [sessões...]
cd "$(dirname "$0")/.." || exit 1
C=~/.cache/sistematicas-healpix/colab
S=${*:-mocks cpu1 cpu2 gpu}
for s in $S; do (timeout 200 colab exec -s $s -f $C/empacotar.py >/dev/null 2>&1; timeout 300 colab download -s $s /content/res.tgz $C/res_$s.tgz >/dev/null 2>&1 && mkdir -p saidas/lote/json/$s && tar xzf $C/res_$s.tgz -C saidas/lote/json/$s) & done; wait
.venv/bin/python scripts/agregar_lote.py > saidas/lote/ultimo.txt 2>&1 && .venv/bin/python scripts/painel_lote.py; tail -25 saidas/lote/ultimo.txt
