# Passagem ao Codex: rodada 2 (exposições como entradas e mudança de população)

Responda em português. Leia antes `codex/RELATORIO-CODEX-1.md` e `codex/RELATORIO-CODEX-2.md` (seções 2 e 3): o vazamento com dobras de pixels está confirmado; a referência de desenvolvimento passa a ser a projeção linear de 16 mapas e as dobras em blocos 4/8.

Ambiente igual ao das rodadas anteriores: `.venv/bin/python`, no máximo 4 threads, nada em `/tmp`. O Claude está rodando lotes no Colab (`saidas/mocks_metodos/`, `saidas/grafo/`): não mexa nessas pastas. **Escreva só em** `src/exposicao_feats.py`, `src/populacao.py`, `scripts/c3_*.py`, `saidas/c3/` e `codex/RELATORIO-CODEX-3.md`.

## Tarefa 1 — Mapas derivados das exposições entram como entradas?

A partir dos resumos por pixel do Codex 1 (`saidas/exposicoes/`), monte um conjunto de entradas extras: quantis de seeing e profundidade por banda, número de visitas aceitas, fração de exposições ruins, dispersão de datas/airmass se houver. **Só no Sul (DECaLS+DES)**, onde há cobertura.

- Compare, com dobras em blocos 8 (e a geometria por região como teste de transferência DECaLS↔DES): linear e GAM/boosting com os 16 mapas × com 16 + extras.
- Métricas: χ² de densidade contra cada mapa (inclusive os extras, para ver o que os 16 deixam), pseudo-C_ℓ por banda, e a fração de potência removida num nulo (mocks do Codex 1, família `limpo`) para não premiar vazamento.
- Veredito: as exposições trazem informação além do coadd? Isso justifica o modelo por exposição completo (F)?

## Tarefa 2 — Mudança de população (método L)

Procure em `dados/lrg_xcorr/catalogs/` os catálogos de LRG (o download pode ainda estar em curso; use o que houver). Teste se a **composição** da amostra muda com profundidade, seeing e EBV: distribuição de photo-z, cores e magnitudes por quantil de cada mapa (KS/Anderson e deslocamento de média com erro por blocos). Estime quanto da tendência de densidade vem de população mudando (que peso nenhum conserta, porque muda o n(z) e o viés) e o impacto aproximado em C_ℓ via mudança do n(z) efetivo. Se não houver catálogo com colunas suficientes, diga o que falta.

## Entrega

Relatório em `codex/RELATORIO-CODEX-3.md`, atualizado ao fim de cada tarefa, com figuras em `saidas/c3/figuras/`. Trabalhe de forma autônoma até o fim.
