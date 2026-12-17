# Desafio: inferência no nível do campo que resolva o que nenhuma regressão resolve

Responda em português. Este é o problema mais difícil do projeto, e é de propósito. Leia antes `codex/RELATORIO-CODEX-2.md` (seções 2.5 e 3.3).

## O problema

Todas as abordagens até agora (pesos lineares, GAM, boosting, rede, projeção linear, prior gaussiano) falham na **contaminação aditiva** (família `aditiva` dos seus mocks: intrusos estelares que não seguem δ). Mesmo corrigindo pelo F verdadeiro a amplitude fica em −6%, porque a fração de intrusos dilui o contraste: $n = \bar n f[(1-p)(1+\delta)F + p\,G]$, e um peso multiplicativo não separa as duas partes. E a regressão aprende $F(s)[1+E(\delta\mid s)]$, que mistura sinal com sistemática (vazamento, seção 2).

## O desafio

Construa uma **inferência conjunta no nível do campo** que estime ao mesmo tempo:

- o campo δ (lognormal ou gaussiano em log, com espectro parametrizado por amplitude A e, se chegar lá, inclinação);
- a resposta multiplicativa $F(s)$ suave nos mapas (spline/GAM ou rede pequena, com prior);
- a componente aditiva $p(s)\,G(s)$ (pureza dependente de estrelas/EBV), com a forma restrita por física: $G$ só depende de mapas estelares e não tem clustering.

Com verossimilhança de Poisson nas contagens e amostragem (HMC/NUTS em JAX, blackjax ou numpyro; ou VI se HMC não couber) em nside 64 primeiro, depois 128 se der.

**Ponto crucial: identificabilidade.** A degenerescência $F\to Fe^{h},\ (1+\delta)\to(1+\delta)e^{-h}$ tem de ser quebrada por algo explícito: δ não pode ser função dos mapas (prior de δ isotrópico com espectro dado + F restrita a poucos graus de liberdade), e a parte aditiva se separa porque não tem a variância de clustering. Mostre que isso funciona ou demonstre com clareza onde não funciona.

## Critérios de sucesso (congelados antes)

Em pelo menos 30 céus das famílias `limpo`, `nao_linear` e `aditiva` (sementes 0–49, não use as do Colab):

1. viés de A menor que 0,2 σ_ref em todas as três famílias, **incluindo a aditiva**;
2. cobertura do intervalo de 68% entre 55% e 80%;
3. custo de largura frente ao nulo sem mitigação abaixo de 20%.

Se não atingir, entregue o melhor que conseguir com o diagnóstico honesto do porquê (qual degenerescência sobra, quanto a pureza é identificável, o que faria a diferença: mais bins de z? cross com outro traçador?).

## Regras

- Escreva só em `src/campo/`, `scripts/c4_*.py`, `saidas/c4/`, `codex/RELATORIO-CODEX-4.md`. Não mexa em `saidas/mocks_metodos`, `saidas/grafo` (Colab rodando) nem em `saidas/c3` (outra sessão).
- No máximo 4 threads locais; nada em `/tmp`. Se precisar de GPU, escreva o script pronto para o Colab e diga no relatório: o Claude roda.
- Atualize o relatório a cada etapa. Trabalhe de forma autônoma até o fim.
