# Codex 5, rodada 4: calibrar a seleção inteira

Continue do RELATORIO-CODEX-10. Escreva só em `src/transferencia/`, `src/simtreino/`, `scripts/c13_*.py`, `saidas/c13/`, `codex/RELATORIO-CODEX-13.md`.

**Novidades.** O lote do Colab fechou: 160 céus por família para linear, quadrática e boosting em blocos; o boosting com dobras aleatórias fica em ~82 (o resto não será rodado); a rede em grafo tem só 1–2 céus. Reagregado em `saidas/lote/`. O pacote `c7_colab.zip` (H em GPU, mais I) entra na A100 hoje à noite, logo depois da rodada do Codex 4; os resultados chegam em `saidas/c7/a100/`.

1. **Seleção calibrada de ponta a ponta.** A rodada 3 mostrou que o detector acha o par certo, mas aplicar a calibração antiga de CF5 aos pesos novos subiu o excesso em 2–9 de 1% para 7%. Trate o procedimento inteiro (CF5 → detector → expansão → I) como um só estimador e calibre I com ele dentro do laço, em nulos independentes, com cross-fitting. Meça auto e cruzado juntos.
2. **Direção ortogonal.** Só houve recuperação com funções espaciais explícitas. Teste um dicionário com poucos modos espaciais de baixa ordem (harmônicos até ℓ 3 por região, por exemplo) com penalidade e seleção pelo mesmo detector; diga qual é o custo nos limpos.
3. **Resultados da A100.** Quando chegarem, compare H em GPU com a versão CPU da rodada 2 e atualize o placar.
4. **Certificação a 95%.** A quadrática + I passou pelos centrais mas não a 95%: estime quantos céus de teste seriam necessários para certificar (ou refutar) com a régua de 0,2, e peça ao Claude o lote no Colab se valer a pena.

Pedidos de Colab: `tuios send-agent-message -s session-0 -w c322ea43`. Relatório atualizado por tarefa. Trabalhe até o fim.
