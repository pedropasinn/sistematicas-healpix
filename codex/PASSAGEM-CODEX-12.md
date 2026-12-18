# Codex 2, rodada 6: o excesso em ℓ 2–7 e a família não linear no f_NL

Continue do RELATORIO-CODEX-9. Escreva só em `src/fnl/`, `scripts/c12_*.py`, `saidas/c12/`, `codex/RELATORIO-CODEX-12.md`.

O veredito da rodada 5 foi claro: a projeção 18 conserta o seeing, mas falha na não linear (+17) e a cobertura no nulo ficou em 47–51%. Os dados reais mostram excesso no auto do bin 1 em ℓ 2–4 (+7,7 em resíduo padronizado). Esta rodada ataca essas três coisas, nesta ordem.

1. **Cobertura no nulo.** Antes de qualquer contaminação: por que 47%? Teste a aproximação gaussiana da verossimilhança em ℓ baixo (troque por uma forma com assimetria, p. ex. Hamimeche–Lewis ou a gaussiana na variável transformada), a covariância estimada com poucos céus e a dependência da covariância em f_NL. Calibre nos próprios limpos e valide em outro lote independente.
2. **Excesso em ℓ 2–7.** Separe por região (norte, DECaLS, DES) e por hemisfério galáctico; compare com os mapas que entram (e com os que não entram) na base; repita com a máscara mais conservadora de estrelas e EBV. Diga se o excesso é sistemática residual identificável ou compatível com f_NL.
3. **Não linear.** Dê respostas distintas por bin, e teste projeção de termos quadráticos selecionados (os pares que o detector do Codex 5 aponta, ver `codex/RELATORIO-CODEX-10.md`) dentro da verossimilhança. Meça o custo em σ(f_NL).

O Colab está disponível: se o lote de céus for o gargalo, monte um pacote `--somente-lote` em `saidas/c12/` e avise o Claude (`tuios send-agent-message -s session-0 -w c322ea43`). Relatório atualizado por tarefa. Trabalhe até o fim.
