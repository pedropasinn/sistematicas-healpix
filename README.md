# Sistemáticas HEALPix

Protótipo de mitigação de sistemáticas de imageamento (profundidade, seeing, poeira, estrelas) em mapas HEALPix de contagem de galáxias, sem apagar o sinal cosmológico nas grandes escalas. Tudo foi feito com a amostra pública de LRGs do DESI Legacy Imaging DR9 e com céus simulados (lognormais, CAMB).

**Comece pelo relatório:** [`notas/relatorio-mateus/relatorio.pdf`](notas/relatorio-mateus/relatorio.pdf) (versão em inglês: [`en/report.pdf`](notas/relatorio-mateus/en/report.pdf)). Para ver o fluxo principal rodando, abra [`notas/exemplo.ipynb`](notas/exemplo.ipynb). O diário de método, com mais figuras, está em `notas/painel/index.html` (abra no navegador).

## Organização

- `src/` — dados, métodos de correção (linear, quadrática, GAM, rede, boosting, grafo), espectros, campo (HMC em JAX), treino em simulações, transferência e f_NL.
- `scripts/` — cada rodada tem os seus (`cN_*.py`); `rodar_mocks_metodos.py` e `colab_trabalhador.py` geram o lote de céus.
- `codex/` — `PASSAGEM-CODEX-N.md` é o pedido de cada rodada; `RELATORIO-CODEX-N.md`, o relatório, com tabelas, critérios congelados e como reproduzir.
- `notas/` — relatório final, diário de método e o dossiê inicial.

## Como rodar

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/baixar_dados.sh          # mapas públicos do DESI, ~1 GB, em dados/lrg_xcorr/
.venv/bin/python -m pytest tests -q
```

Cada `codex/RELATORIO-CODEX-N.md` traz os comandos que geram as suas tabelas e figuras em `saidas/cN/`. As rodadas do campo (HMC em JAX) e os lotes grandes de céus simulados foram feitos numa GPU A100 no Colab, a partir dos pacotes gerados por `scripts/cN_pacote.py`; o resto roda em CPU.

## Com os dados de outro survey

`src/entrada.py` lê mapa de contagens, máscara (ou fração de área) e moldes de sistemáticas em FITS HEALPix (mapas completos ou tabelas parciais com coluna de pixel), `.npy` ou arrays, confere nside, ordenação, pixels ausentes e unidades, e devolve o mesmo dicionário que `src/dados.py` devolve para o DESI. Assim os métodos e espectros funcionam sem mudança:

```python
from src.entrada import carregar_mapas
d = carregar_mapas("contagens.fits", mascara="fracarea.fits",
                   sistematicas={"EBV": "ebv.fits", "seeing": "psf.fits", "estrelas": "estrelas.fits"})
```

O notebook `notas/exemplo.ipynb` mostra os dois caminhos e roda a correção linear e o boosting com dobras em blocos, em menos de um minuto em CPU.

## Dados

Os mapas vêm de <https://data.desi.lbl.gov/public/papers/c3/lrg_xcorr_2023/v1/> (Zhou et al. 2023) e os espectros do DESI DR1 de <https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/zcatalog/v1/>. Nada disso é versionado.

## Saídas

`saidas/` é ignorada pelo git, mas as tabelas, logs e figuras citados nos relatórios (cerca de 20 MB) foram incluídos para que os links funcionem no GitHub. Ficaram de fora os pacotes do Colab (`*.zip`), as cadeias e caches em `*.npz` e as tabelas grandes (`saidas/c9/estimativas.csv`, `saidas/c13/ceus.csv`, `saidas/c12/ajustes.csv.gz`, `saidas/c14/*.csv.gz`), cerca de 820 MB no total. Eles estão nesta pasta do Google Drive, com a mesma estrutura de `saidas/`: <https://drive.google.com/drive/folders/11G_0AgkAix2DFvRo65DJifoHUksm6mB2>. Baixe a pasta e copie o conteúdo para a raiz do repositório; também se regeneram pelos scripts de cada rodada.

Feito com agentes de IA (Claude, da Anthropic, coordenando; Codex, da OpenAI) e Google Colab, em 17/12/2026.
