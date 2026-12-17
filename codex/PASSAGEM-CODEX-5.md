# Desafio H: treinar o estimador de sistemáticas só em simulações

Responda em português. Leia antes `codex/RELATORIO-CODEX-2.md` (o vazamento) e `codex/RELATORIO-CODEX-1.md` (os mocks).

## A ideia

Todo método que ajusta F nas contagens reais pode aprender δ (vazamento) porque o alvo do treino contém δ. Aqui o alvo é **o F verdadeiro de céus simulados**: o modelo nunca vê o δ real como alvo, então não tem como aprendê-lo. Ele aprende *o estimador*, de forma amortizada.

Arquitetura sugerida (pode melhorar):

- **Codificador do céu (Deep Sets / Set Transformer):** sobre todos os pixels, $\phi(s_i,\ t_i=n_i/(\bar n f_i),\ f_i)$ → média/atenção → vetor de contexto $c$ que resume "como a densidade responde aos mapas neste céu".
- **Cabeça por pixel:** $\log \hat F_j = \psi(s_j, c)$ (e, se ousar, uma saída para a pureza $p(s_j)$ da contaminação aditiva).
- **Perda:** erro quadrático ponderado por $f$ de $\log\hat F - \log F_{\rm verd}$, mais um termo que penalize potência removida no céu limpo.

Simulações para treino (barato e combinatório):

- banco de campos δ lognormais (gere com `src/mocks.py`; ~200–2.000 δ, sementes ≥ 10.000 para não colidir com validação);
- **F aleatórias por amostragem de um prior amplo de funções:** combinações lineares e quadráticas aleatórias dos mapas, limiares, interações, halos estelares não locais, degraus regionais, componente aditiva com pureza aleatória; reamostre F para cada δ (aumento combinatório) e faça o Poisson na hora, na GPU.

## Teste que decide (congelado antes)

Validação nas **cinco famílias do Codex 1 (sementes 0–49), excluídas do prior de treino na forma exata** — o ponto é generalizar para funções que o modelo não viu:

1. erro de F (rms de $\hat F/F-1$) menor que o da projeção linear de 16 mapas em pelo menos 3 das 5 famílias;
2. potência removida no céu limpo em ℓ 2–9 e 80–129 menor que a do linear com blocos 8 (tabela do Codex 2);
3. viés da amplitude A dentro de 0,2 σ_ref nas famílias não aditivas.

Teste também a sensibilidade: treine com prior estreito e com prior largo e mostre o que acontece quando a sistemática real está fora do prior (é o ponto fraco do método; seja honesto).

## Escala e máquina

- Desenvolva e valide **em nside 64 localmente** (máx. 4 threads, nada em `/tmp`).
- Deixe pronto `scripts/c5_treinar_colab.py` para **nside 256 numa A100** (o Claude roda no Colab): gera/baixa o que precisar, usa a GPU, grava checkpoints e é retomável.
- Escreva só em `src/simtreino/`, `scripts/c5_*.py`, `saidas/c5/`, `codex/RELATORIO-CODEX-5.md`. Não mexa em `saidas/c3`, `saidas/c4`, `saidas/mocks_metodos`, `saidas/grafo`.

Trabalhe de forma autônoma até o fim; atualize o relatório a cada etapa.
