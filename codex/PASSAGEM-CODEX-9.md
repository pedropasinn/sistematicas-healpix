# Codex 2, rodada 5: o pipeline de ponta a ponta para f_NL

Continue do RELATORIO-CODEX-6. Escreva só em `src/fnl/`, `scripts/c9_*.py`, `saidas/c9/`, `codex/RELATORIO-CODEX-9.md` (não toque em saidas/c7, saidas/c8, saidas/mocks_metodos, saidas/grafo, saidas/lote).

O objetivo é responder à pergunta que um cosmólogo faria: **com a mitigação escolhida, f_NL é recuperado sem viés e com que σ?**

1. **Mocks com f_NL conhecido.** Use `scripts/gerar_mocks.py --fnl` (o gerador do Codex 1 já aceita; confira o termo de viés dependente de escala) para f_NL ∈ {0, +25, −25} com sementes novas (≥ 20.000), mesmas cinco contaminações e a injeção de seeing da sua rodada 4. Se o lote ficar pesado, deixe o script pronto para o Colab e mande mensagem ao Claude (`tuios send-agent-message -s "$TUIOS_SESSION" -w c322ea43 '...'`).
2. **Estimador.** Verossimilhança conjunta (A, f_NL) com projeção de 16 e 18 mapas, em nside 32/64, faixa de ℓ explícita; inclua o termo de população marginalizado (sua função `marginalizar`). Compare com o estimador por pesos (linear blocos 8) + correção pela função de transferência R_ℓ medida em céus independentes (método I).
3. **Quatro bins.** Estenda para os bins 1–4 com covariância cruzada (o f_NL entra com b−p diferente por bin). Meça o ganho em σ(f_NL) e se a projeção por bin ou comum muda o resultado.
4. **Critérios congelados:** viés de f_NL < 0,2 σ em todas as famílias não aditivas e na injeção de seeing; cobertura de 68% entre 55% e 80%; σ(f_NL) com projeção ≤ 1,2 × σ sem sistemática.
5. **Dados reais.** Aplique a configuração que passar e reporte f_NL dos dados (bin 1 e combinado), deixando claro o que ainda não está modelado (pureza; isso vem do Codex 4, rodada 2).

Relatório atualizado por tarefa. Trabalhe até o fim.
