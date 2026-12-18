# Sistemáticas HEALPix

Protótipo de mitigação de sistemáticas de imageamento (profundidade, seeing, poeira, estrelas) em mapas HEALPix de contagem de galáxias, sem apagar o sinal cosmológico nas grandes escalas. Tudo foi feito com a amostra pública de LRGs do DESI Legacy Imaging DR9 e com céus simulados (lognormais, CAMB).

**Comece pelo relatório:** [`notas/relatorio-mateus/relatorio.pdf`](notas/relatorio-mateus/relatorio.pdf). O diário de método, com mais figuras, está em `notas/painel/index.html` (abra no navegador).

## Organização

- `src/` — dados, métodos de correção (linear, quadrática, GAM, rede, boosting, grafo), espectros, campo (HMC em JAX), treino em simulações, transferência e f_NL.
- `scripts/` — cada rodada tem os seus (`cN_*.py`); `rodar_mocks_metodos.py` e `colab_trabalhador.py` geram o lote de céus.
- `codex/` — `PASSAGEM-CODEX-N.md` é o pedido de cada rodada; `RELATORIO-CODEX-N.md`, o relatório, com tabelas, critérios congelados e como reproduzir.
- `notas/` — relatório final, diário de método e o dossiê inicial.

## Dados

Os mapas públicos ficam em `dados/lrg_xcorr/misc/` (fora do git) e vêm de
<https://data.desi.lbl.gov/public/papers/c3/lrg_xcorr_2023/v1/misc/>. Os espectros do DESI DR1 vêm de <https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/zcatalog/v1/>. As saídas (`saidas/`) não são versionadas: cada relatório diz como regenerá-las.

Feito com agentes de IA (Claude, da Anthropic, coordenando; Codex, da OpenAI) e Google Colab, em 17/12/2026.
