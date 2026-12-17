# Rodada 6 · Seeing, amplitude e composição das LRGs

Main DR9, bin 1. Uso o mesmo céu da [rodada 3](RELATORIO-CODEX-3.md), a [verossimilhança da rodada 2](RELATORIO-CODEX-2.md) e os mocks do Codex 1. Os erros com ± são um erro padrão, salvo indicação em contrário. P10 é o percentil 10 do seeing das visitas aceitas, em segundos de arco. Valores maiores correspondem a imagens piores.

## 1. Seleção sem consultar o teste

**O par P10 r e z venceu entre os 435 pares possíveis. Na reserva recuperou 88,6% do ganho dos 30 extras, com intervalo de 95% de 81,9% a 96,4%.** Os 87% anteriores são compatíveis com o teste. A reserva é independente da escolha nesta rodada. O céu inteiro já havia sido examinado na anterior, portanto ainda é desejável uma réplica externa.

Fixei o [sorteio e o critério](../saidas/c6/plano.json) antes de calcular as pontuações. Permutei os 353 pais NSIDE 8 do Sul com semente 61001. Separei os 176 primeiros (139.870 pixels em NSIDE 256) para desenvolvimento e os outros 177 (134.589 pixels) para avaliação. Mantive juntos todos os filhos de cada pai. Não usei uma faixa de separação angular entre os blocos.

No desenvolvimento, a posição do pai no sorteio módulo cinco determina a dobra. Para cada par acrescentei as duas splines às dos 16 mapas e fiz um passo de Newton do GAM de Poisson a partir da taxa uniforme, com nós do treino e penalização da rodada 3. Essa aproximação permite resolver os 435 ajustes por dobra a partir da mesma matriz de informação. O critério foi a soma da log-verossimilhança relativa ao uniforme nas dobras de validação, com média perfilada. P10 r e z marcou 2.150,5. O segundo par, mediana de r e P10 de z, marcou 2.059,1.

Depois de salvar a classificação, ajustei o GAM até convergir nos 176 pais. A pontuação na reserva foi −294,3 com 16 mapas, 1.929,9 com o par vencedor e 2.216,2 com 46 mapas. A fração é (1.929,9 + 294,3) / (2.216,2 + 294,3). O denominador tem intervalo de 95% de 1.747 a 3.299. Usei 10.000 reamostragens dos 177 pais com previsões e normalizações fixas. O intervalo é condicional à divisão e ao treino. Ele quantifica ganho de previsão de contagens, sem garantir recuperação da amplitude cosmológica.

[Classificação por dobra](../saidas/c6/ranking.csv) · [Pontuação por pai reservado](../saidas/c6/reserva.csv) · [Execução](../saidas/c6/selecao.log)
