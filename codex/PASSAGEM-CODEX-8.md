# Codex 4, rodada 2: pureza calibrada, quatro bins e GPU

Continue do RELATORIO-CODEX-4. Escreva só em `src/campo/`, `scripts/c8_*.py`, `saidas/c8/`, `codex/RELATORIO-CODEX-8.md` (não toque em saidas/c6, saidas/c7, saidas/mocks_metodos, saidas/grafo). Mesmos critérios congelados e os mesmos céus.

1. **Calibração externa da pureza com espectros DESI.** O Codex 2 achou 153.182 objetos com Z_SPEC no Sul em `dados/lrg_xcorr/catalogs/dr9_lrg_pzbins.fits` (veja RELATORIO-CODEX-3, seção 2.4, e confira colunas de tipo espectral/ZWARN se houver). Meça a fração de estrelas (z ≈ 0 ou classe STAR) entre alvos LRG em função do mapa estelar, EBV e profundidade, com erros por blocos; cuide da seleção dos alvos espectroscópicos (não são aleatórios). Transforme isso num prior para p(s) e verifique, nos céus, que o prior calibrado elimina o falso positivo do modelo restrito e reduz a largura para < 1,20.
2. **Quatro bins de photo-z conjuntos.** `src.dados.carregar_tabela(bin=k)` para k = 1..4: mesma lei de intrusão (mesma G e p proporcional à densidade de alvos estelares), campos δ correlacionados entre bins vizinhos. Gere mocks multi-bin coerentes (estenda o gerador sem quebrar o do Codex 1) e meça o ganho em largura e na separação p × A.
3. **GPU para valer.** Prepare `scripts/c8_gpu.py` (JAX com CUDA, retomável, grava cadeias por céu) para: cadeias longas (≥ 4 cadeias × 2.000 retidos) nos 50 céus em 64 e 32 em 128, o modelo livre com transporte conjunto, e nside 256 em alguns céus. Antes, rode um piloto curto local para estimar tempos. Quando estiver pronto, **avise no relatório e mande mensagem ao Claude** (`tuios send-agent-message -s "$TUIOS_SESSION" -w c322ea43 'texto'`): ele abre a A100 e roda.
4. Aplique a melhor versão aos dados reais (bin 1 e, se der, os 4 bins): Â, p estimado e a comparação com a projeção linear.

Relatório atualizado por tarefa. Trabalhe até o fim.
