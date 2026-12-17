# Codex 2, rodada 4: os dois mapas de seeing, de forma honesta

Continue do seu RELATORIO-CODEX-3. Escreva só em `src/seeing/`, `scripts/c6_*.py`, `saidas/c6/`, `codex/RELATORIO-CODEX-6.md`. Mesmas regras (4 threads, nada em /tmp; não toque em saidas/mocks_metodos, saidas/grafo, saidas/c4, saidas/c5).

1. **Teste independente dos P10 de seeing r e z.** Você os escolheu depois de ver os resíduos; refaça a seleção de forma cega: escolha por validação em metade dos pais nside 8 (sorteio fixo antes) e avalie na outra metade. Confirme ou derrube os 87%.
2. **Na projeção, não nos pesos.** Repita a inferência conjunta linear (sua rodada 2) com 16 e com 18 mapas: deslocamento de Â nos dados reais, custo de largura e viés nos 50 céus de cada família. Pergunta: os dois mapas mudam a amplitude nos dados além do que custam nos céus?
3. **Injeção de seleção nos céus.** Construa nos mocks uma contaminação que depende do P10 de seeing (com a forma e amplitude medidas nos dados, inclusive o efeito na fração fraca) e meça: a projeção com 16 mapas deixa quanto de viés? Com 18? E o GAM 18 com blocos?
4. **Efeitos por região com regularização.** Coeficientes por região (Norte, DECaLS, DES) com prior hierárquico que os puxa para um valor comum; compare a transferência com a sua tabela 1.4.
5. **Mudança de população no espectro.** Transforme o −1,44 pp num termo de viés por escala que possa ser marginalizado (n(z) dependente de seeing na janela de Limber) e estime quanto isso desloca Â e um f_NL efetivo de ℓ baixo, com incerteza.

Relatório em `codex/RELATORIO-CODEX-6.md`, atualizado por tarefa. Trabalhe até o fim.
