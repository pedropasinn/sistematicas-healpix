# Codex 5, rodada 2: consertar as duas falhas que você achou

Continue do RELATORIO-CODEX-5. Escreva só em `src/simtreino/`, `scripts/c7_*.py`, `saidas/c7/`, `codex/RELATORIO-CODEX-7.md` (pode reusar seu código; não toque em saidas/c4, saidas/c6, saidas/mocks_metodos, saidas/grafo). Mesmos critérios congelados da rodada anterior e mesmos 50 céus de validação, nside 64.

1. **Cortar a dependência do contexto em δ.** Testes, nesta ordem, cada um medido pela sua decomposição "próprio − outro":
   - *cross-fitting* espacial: contexto calculado num conjunto de pais e aplicado nos outros (2 e 5 partes, blocos 8), combinando as F;
   - contexto calculado em δ "branqueado": projetar fora do contexto os modos que a covariância do sinal S prevê (c ← c − E[c | δ] estimado em simulações, ou c pela razão de verossimilhança com C = S + N);
   - treinar o estimador para ser **insensível a δ**: aumento de dados com o mesmo F e vários δ, penalizando a variância de F̂ entre δ (um termo adversarial/invariância).
2. **Calibrar o que sobra (H + I).** Com o estimador congelado, medir em simulações independentes a resposta R(ℓ) e o deslocamento em A como função do contexto, e corrigir. Verifique se a correção é estável quando a sistemática está fora do prior.
3. **Base com o que os dados mostram.** O Codex 2 mostrou que os P10 de seeing em r e z (saidas/c3/atributos.npz) capturam ~88% do ganho das exposições, confirmados em seleção cega. Inclua-os (e só eles) na base e refaça o teste das interações ausentes e da ortogonal.
4. **A100 só se valer.** Se algum dos itens acima passar os critérios em 64, deixe `scripts/c7_a100.py` pronto e retomável para nside 256 e diga no relatório; o Claude roda na hora. Se nenhum passar, diga com clareza o limite fundamental.

Relatório em `codex/RELATORIO-CODEX-7.md`, atualizado por tarefa. Trabalhe até o fim.
