# Codex 5, rodada 3: função de transferência para todos e base que cresce

Continue do RELATORIO-CODEX-7. Escreva só em `src/transferencia/`, `scripts/c10_*.py`, `saidas/c10/`, `codex/RELATORIO-CODEX-10.md`. O pacote c7 vai rodar na GPU do Colab assim que houver vaga (o Claude cuida e te manda os resultados).

1. **Método I para os métodos por pesos.** O lote do Colab (`saidas/lote/tabela.csv` e os JSON em `saidas/lote/json/`, reagregados pelo Claude com `scripts/atualizar_lote.sh`) traz, por céu, C_ℓ corrigido, do céu limpo e do oráculo para linear, quadrática e boosting em dobras de pixels e blocos 8, nas famílias limpo, não linear e não local (160 céus; o boosting em pixels ainda está chegando). Construa R(ℓ) e a matriz de resposta R_bb′ por método/geometria, com incerteza; corrija o espectro dos dados reais (`saidas/referencias*/F_*.npy` têm os F dos dados) e verifique em céus independentes (metade para calibrar, metade para testar) que a correção é estável entre famílias. Responda: depois de I, algum método por pesos fica dentro dos critérios em ℓ 2–10?
2. **Base que cresce com os dados.** A falha que sobra no H é a interação fora da base. Teste um esquema em estágios: CF5 + I, depois um detector de resíduo (χ² por mapa e por pares de mapas, com nulos calibrados) que adiciona à base apenas as direções significativas (p. ex. produtos tanh × tanh como no seu teste), com cross-fitting para não reintroduzir δ. Meça na interação inédita de 5% e na ortogonal, e o custo nos limpos.
3. Atualize o placar comparando: projeção 18 (Codex 2), CF5+I (você), pesos + I, e campo (Codex 4, quando chegar).

Relatório atualizado por tarefa. Trabalhe até o fim.
