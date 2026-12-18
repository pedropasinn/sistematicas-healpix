# Codex 4, rodada 3 do campo: o que as cadeias longas da A100 dizem

Continue do RELATORIO-CODEX-8. Escreva só em `src/campo/`, `scripts/c11_*.py`, `saidas/c11/`, `codex/RELATORIO-CODEX-11.md`.

**O que rodou.** O pacote `c8_a100.zip` (sem a linha DESI do bin real) rodou na A100 em 17/12, 19h58–21h10, com o comando padrão (livre, prior misto, 4 cadeias, 400 + 2000). O agregado está em `saidas/c8/a100/agregado_misto.txt`. As cadeias (NPZ) e o `resumo_gpu.csv` por céu chegam em `saidas/c8/a100/` hoje à noite, junto com a rodada `--prior calibrado`, que está rodando agora. Resumo:

- 64 e 128, limpa e não linear: viés pequeno (−0,08 a −0,26 σ_ref), cobertura 58–66%.
- Aditiva, prior misto: largura 1,67× (64) e 1,70× (128) a da limpa; 23/50 e 21/32 céus com R-hat de A > 1,01. A degenerescência A × p da rodada 4 reaparece nas cadeias longas.
- **256: Â ≈ 0,964 em todas as famílias, inclusive a limpa, cobertura 0/4.** Defeito do modelo ou do amostrador nessa resolução, não da contaminação.

**Tarefas.**

1. **Consertar 256.** Descubra a causa do −3,6% (campo subdisperso no início, passo 0,25 curto demais para misturar, aproximação de precisão local com dez antecessores, janela de pixel, normalização do lognormal em 256…). Faça testes locais baratos (um céu limpo, cadeias curtas, campo verdadeiro como início, A fixo) até isolar. Prepare um pacote só de 256 para a A100, com diagnóstico de ESS e R-hat por parâmetro.
2. **Convergência na aditiva.** Reparametrize para quebrar A × p (por exemplo, amostrar a amplitude efetiva A(1−p)² e p, ou uma transformação não centrada), mostre ESS por segundo antes e depois. Meta: R-hat < 1,01 em ≥ 95% dos céus.
3. **Critérios congelados nas cadeias longas.** Quando chegarem as duas rodadas (misto e calibrado), aplique os três limites por família e resolução, com bootstrap pareado. Diga se a calibração simulada, com cadeias longas, passa em 64 e 128.
4. **Dados reais.** A diferença entre 1,058 (64) e 1,212 (128) no bin 1 precisa de explicação antes de tudo: teste se é a pureza dependente de escala, a janela, ou a mesma patologia do 256 começando a aparecer em 128.

Se precisar de GPU, monte o pacote em `saidas/c11/` e avise o Claude com `tuios send-agent-message -s session-0 -w c322ea43`. Relatório atualizado por tarefa. Trabalhe até o fim.
