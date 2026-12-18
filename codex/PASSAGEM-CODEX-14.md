# Codex 2, rodada 7: validar a base mista, cobertura fora do nulo e a projeção por região

Continue do RELATORIO-CODEX-12. Escreva só em `src/fnl/`, `scripts/c14_*.py`, `saidas/c14/`, `codex/RELATORIO-CODEX-14.md`.

A rodada 6 deixou três pendências claras. Ataque-as como uma validação congelada: fixe a base, o plano e os cortes **antes** de gerar os céus novos, e não reabra os dados reais até o fim.

1. **Validação independente da base mista.** Novos céus em sementes nunca usadas, com as quatro famílias (limpa, original, distinta, interação) e também uma não linear inédita que nenhuma base viu (por exemplo, resposta a produto de profundidade × EBV com forma diferente das tanh). Compare: 16, 18, controle de três termos de profundidade, base mista (35 modos) e projeção **por região** (ajustes locais no norte, DECaLS e DES, recombinados na janela total antes de medir). Meça viés, cobertura e custo em σ(f_NL).
2. **Cobertura fora do nulo.** Construa a região de confiança por inversão de testes calibrados em vários f_NL (pelo menos −25, −10, 0, +10, +25, +50), à la Neyman, em vez do limite em zero. Diga se a cobertura fica dentro de 55–80% em todos os valores.
3. **O efeito a₁₈ = a₁₆ + d no DES.** Mostre em céus simulados com seeing realista do DES se projetar dois mapas a mais pode **aumentar** a potência em 2–4 (o cruzado com a₁₆ foi +3,44 nos dados). Se sim, proponha a correção (função de transferência da própria projeção, por banda e região) e valide.
4. **Só no fim**, com tudo congelado, abra os dados uma vez e reporte f_NL com a construção validada, ou diga claramente que ainda não dá.

O Colab está disponível e vale usar: se o lote de céus for grande, monte um pacote retomável e divisível em `saidas/c14/` com LEIA-ME e peça ao Claude (`tuios send-agent-message -s session-0 -w c322ea43`). Relatório atualizado por tarefa. Trabalhe até o fim.
