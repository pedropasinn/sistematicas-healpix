# Passagem ao Codex 2: revisão crítica, vazamento pela validação e inferência conjunta linear

Responda e escreva em português. Três sessões trabalham neste projeto ao mesmo tempo:

- **Claude** (coordena): dados, estimador de C_ℓ, métodos de referência. Arquivos: `src/dados.py`, `src/espectro.py`, `src/metodos.py`, `scripts/rodar_referencias.py`, `notas/`.
- **Codex 1**: mocks pareados com contaminação conhecida, dobras e tabela por exposição. Arquivos: `src/mocks.py`, `src/dobras.py`, `src/exposicoes.py`, `scripts/gerar_mocks.py`, `scripts/montar_exposicoes.py`, `tests/`, `saidas/mocks/`, `saidas/exposicoes/`. Passagem dele: `codex/PASSAGEM-CODEX-1.md`.
- **Você (Codex 2)**: as três tarefas abaixo. **Escreva só em** `src/vazamento.py`, `src/conjunta_linear.py`, `scripts/c2_*.py`, `saidas/c2/` e `codex/RELATORIO-CODEX-2.md`. Pode ler tudo e importar de `src/`, mas não edite arquivos dos outros; se precisar de mudança neles, peça no relatório.

## Leia primeiro

1. `notas/PARA-CHATGPT-ASTRA.md`: o dossiê completo (contexto, paper, métodos, críticas, dados). Foi escrito para um revisor externo; você é esse revisor, com acesso a tudo.
2. `~/.cache/sistematicas-healpix/RESPOSTA-CODEX.md`: o parecer anterior de outra sessão sua (gpt-6.3-astra). Não precisa concordar com ele.
3. `src/dados.py`, `src/espectro.py`, `src/metodos.py`, `scripts/rodar_referencias.py` e os resultados em `saidas/referencias*/resumo.json`.

## Ambiente

- Python: `.venv/bin/python` (3.12) com numpy, scipy, pandas, astropy, healpy, fitsio, scikit-learn, lightgbm, pygam, matplotlib, glass, camb, jax, torch (CPU). Sem NaMaster: use pseudo-C_ℓ de `src/espectro.py`.
- Dados: `from src.dados import carregar_tabela; t = carregar_tabela(bin=1)` → `hpix, n, fpix, s (N×16), nomes, regiao, nside=256`.
- Máquina: 12 núcleos e 15 GB **compartilhados com duas outras sessões**. Use no máximo 4 threads (`OMP_NUM_THREADS=4`, `num_threads=4` no LightGBM, `torch.set_num_threads(4)`). Não use `/tmp` (é RAM). O que precisar de horas de CPU ou GPU vira script pronto para o Colab, descrito no relatório.

## Tarefa 1 — Revisão crítica (texto)

Em `codex/RELATORIO-CODEX-2.md`, seção 1: responda às 9 perguntas da seção 9 do dossiê. Seja duro; discorde do Claude e do Codex 1 quando tiver argumento.

## Tarefa 2 — O vazamento pela validação cruzada é real?

Achado do Claude nos dados reais (LRG bin 1): o boosting de Poisson (`src/metodos.py`, `ajustar_boost`) com dobras de **pixels aleatórios** derruba o χ² de densidade contra os mapas de 3.808 para 21 (128 bins, abaixo do ruído) e reduz em 8% o pseudo-C_ℓ em ℓ = 80–130. Com dobras em **blocos de nside 8**, o χ² fica em 675 e ℓ = 80–130 não muda. A hipótese é que a combinação dos 16 mapas funciona como impressão digital da posição e o modelo aprende δ.

Decida isso com experimentos, em `src/vazamento.py` + `scripts/c2_vazamento.py`:

1. **Impressão digital:** quão bem os 16 mapas preveem a posição (RA, Dec) ou o bloco pai (nside 8, 16, 32)? Use um classificador/regressor com validação em blocos e em pixels aleatórios.
2. **Mock nulo rápido:** δ gaussiano (healpy.synfast com C_ℓ do CAMB ou um C_ℓ de lei de potência ajustado aos dados), Poisson com $\bar n f_{\rm pix}$ e **sem contaminação**. Rode linear, quadrática, boosting e rede (`prever_fora_da_dobra`) com dobras aleatórias e com blocos de nside 4, 8 e 16. Meça a potência removida por faixa de ℓ: $\langle \hat C_\ell^{\rm mit}\rangle/\langle \hat C_\ell^{\rm verd}\rangle$. Use pelo menos 10 realizações (pareadas entre geometrias); diga quantas precisaria para uma conclusão firme.
3. **Teoria linear:** para a regressão linear com previsão fora da dobra, construa o operador $H$ (em nside 32 ou 64, para caber na memória) e preveja $S_{\rm corr}=(I-H)S(I-H)^T$ para as duas geometrias. Compare com o empírico.
4. Quando os mocks do Codex 1 aparecerem em `saidas/mocks/bin1/`, repita o item 2 também nos contaminados (eles têm F verdadeiro): a geometria muda o resíduo de sistemática?

Entregue figuras em `saidas/c2/figuras/` e um veredito claro na seção 2 do relatório.

## Tarefa 3 — Inferência conjunta, versão linear gaussiana (método G no limite linear)

O Codex 1 sugeriu começar por $y=\delta+X\beta+\epsilon$ com $\beta\sim\mathcal N(0,\Lambda)$, em que marginalizar β soma $X\Lambda X^T$ à covariância. Implemente em `src/conjunta_linear.py` + `scripts/c2_conjunta.py`:

- Rebaixe os dados para nside 32 (ou 64, se couber; some contagens e áreas, faça média ponderada dos mapas por área).
- Verossimilhança gaussiana em pixel com covariância completa $C(\theta)=S(A)+N+X\Lambda X^T$, com $S$ vindo de um C_ℓ de referência multiplicado por uma amplitude $A$ (ou de um parâmetro tipo $f_{\rm NL}$ via $\Delta b(\ell)\propto 1/k^2$, se conseguir; documente).
- Compare quatro casos: sem mitigação; projeção dura ($\Lambda\to\infty$, mode projection); prior informativo $\Lambda$ (por exemplo, da dispersão dos coeficientes entre regiões); e prior só para os 3 mapas principais (EBV, estrelas, profundidade z).
- Meça viés e largura de $A$ (e de $f_{\rm NL}$, se implementado) nos mocks nulos rápidos da Tarefa 2 e, depois, nos mocks do Codex 1; aplique aos dados reais.
- Seção 3 do relatório: quanto custa, em incerteza, cada nível de ignorância sobre a sistemática, e se isso supera a regressão por pesos.

## Ritmo

Trabalhe de forma autônoma até concluir. Atualize o relatório ao fim de cada tarefa, para o Claude poder ler resultados parciais. Se algo parecer errado no código do Claude (por exemplo, o estimador de ruído ou a normalização dos pesos), diga com evidência no relatório.
