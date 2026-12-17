# Rodada 6 · Seeing, amplitude e composição das LRGs

Main DR9, bin 1. Uso o mesmo céu da [rodada 3](RELATORIO-CODEX-3.md), a [verossimilhança da rodada 2](RELATORIO-CODEX-2.md) e os mocks do Codex 1. Os erros com ± são um erro padrão, salvo indicação em contrário. P10 é o percentil 10 do seeing das visitas aceitas, em segundos de arco. Valores maiores correspondem a imagens piores.

**Decisão de desenvolvimento.** Adotaria a projeção de 18 mapas como candidata principal para a amplitude do bin 1, sempre com os 16 como controle. O par foi recuperado sem consultar a reserva, custa menos de 0,02% de largura nos controles limpos e reduz o viés na injeção. O cenário em células ainda supera o orçamento de C2. Antes de usar o resultado para cosmologia, testaria uma resposta não linear de baixa dimensão em céus independentes e manteria a incerteza de composição separada da de pureza.

- **Dados reais.** Os dois mapas reduzem Â em 0,00372 na área completa e 0,01230 no Sul. A direção observada é rara nos nulos. [Seleção e contraste por céu](../saidas/c6/figuras/validacao.png)
- **Injeção.** Na área completa a resposta suave cai de +0,01283 para +0,00436 com os dois mapas. [Curvas e viés residual](../saidas/c6/figuras/injecao.png)
- **Regiões e composição.** A regularização melhora a previsão local em DES ao custo de potência nos nulos. A mudança de n(z) a viés fixo explica uma parcela pequena da escala dos deslocamentos observados. O possível efeito de um viés de galáxias diferente por classe continua em aberto.

## 1. Seleção sem consultar o teste

**O par P10 r e z venceu entre os 435 pares possíveis. Na reserva recuperou 88,6% do ganho dos 30 extras, com intervalo de 95% de 81,9% a 96,4%.** Os 87% anteriores são compatíveis com o teste. A reserva é independente da escolha nesta rodada. O céu inteiro já havia sido examinado na anterior, portanto ainda é desejável uma réplica externa.

Fixei o [sorteio e o critério](../saidas/c6/plano.json) antes de calcular as pontuações. Permutei os 353 pais NSIDE 8 do Sul com semente 61001. Separei os 176 primeiros (139.870 pixels em NSIDE 256) para desenvolvimento e os outros 177 (134.589 pixels) para avaliação. Mantive juntos todos os filhos de cada pai. Não usei uma faixa de separação angular entre os blocos.

No desenvolvimento, a posição do pai no sorteio módulo cinco determina a dobra. Para cada par acrescentei as duas splines às dos 16 mapas e fiz um passo de Newton do GAM de Poisson a partir da taxa uniforme, com nós do treino e penalização da rodada 3. Essa aproximação permite resolver os 435 ajustes por dobra a partir da mesma matriz de informação. O critério foi a soma da log-verossimilhança relativa ao uniforme nas dobras de validação, com média perfilada. P10 r e z marcou 2.150,5. O segundo par, mediana de r e P10 de z, marcou 2.059,1.

Depois de salvar a classificação, ajustei o GAM até convergir nos 176 pais. A pontuação na reserva foi −294,3 com 16 mapas, 1.929,9 com o par vencedor e 2.216,2 com 46 mapas. A fração é (1.929,9 + 294,3) / (2.216,2 + 294,3). O denominador tem intervalo de 95% de 1.747 a 3.299. Usei 10.000 reamostragens dos 177 pais com previsões e normalizações fixas. O intervalo é condicional à divisão e ao treino. Ele quantifica ganho de previsão de contagens, sem garantir recuperação da amplitude cosmológica.

[Classificação por dobra](../saidas/c6/ranking.csv) · [Pontuação por pai reservado](../saidas/c6/reserva.csv) · [Execução](../saidas/c6/selecao.log)

## 2. Projeção linear na inferência conjunta

**O deslocamento nos dados supera o custo nos céus.** Na área completa, ΔÂ = −0,00372, cerca de −0,17 largura nominal de 16 mapas. No Sul, ΔÂ = −0,01230, cerca de −0,50 largura. O custo médio em largura no lognormal limpo é de apenas +0,006% e +0,008%, respectivamente. No conjunto completo, nenhum dos 50 limpos teve queda tão grande e um dos 50 não lineares teve. No Sul nenhum dos 50 de cada família lognormal chegou à queda observada. As famílias lognormais compartilham fases, portanto não são 300 ensaios independentes.

Mantive a verossimilhança gaussiana restrita de C2 em NSIDE 32, com covariância A S + N, monopolo e coeficientes lineares com prior plano integrados, inclusive o determinante de Gram. Os mapas são médias por área dos filhos em NSIDE 256. Mantive a taxa fiducial de 4,309508 por pixel 256 de área plena também no recorte Sul, para coincidir com a geração dos mocks. Na área completa (6.157 pixels em 32) centralizei os P10 pela média de área do Sul coberto e atribuí resposta nula aos pixels sem visitas. Assim preservei exatamente a geometria dos 16 da rodada 2. Repeti no Sul comum (4.645 pixels em 32) para dispensar essa convenção. Não extrapolei valores físicos de seeing para o Norte.

| Área real | Sem projeção | Â com 16 [intervalo] | Â com 18 [intervalo] | ΔÂ | Meia largura 16 → 18 |
|---|---:|---:|---:|---:|---:|
| Completa | 1,02225 | 1,00048 [0,97915, 1,02235] | 0,99676 [0,97550, 1,01855] | −0,00372 | 0,02160 → 0,02153 |
| Sul | 1,00794 | 0,98793 [0,96363, 1,01293] | 0,97564 [0,95160, 1,00036] | −0,01230 | 0,02465 → 0,02438 |

Resultados na área completa. Cada linha usa os mesmos 50 céus com 16 e 18. Viés é a média de Â − 1. O erro de ΔÂ é pareado. Custo é a razão das médias das meias larguras a Δ(−2 ln L) = 1, menos um. A largura também varia com a amplitude recuperada.

| Família | Viés 16 | Viés 18 | ΔÂ médio ± EP | DP de ΔÂ | Largura 16 → 18 | Custo |
|---|---:|---:|---:|---:|---:|---:|
| Gaussiana | −0,00149 | −0,00157 | −0,000083 ± 0,000076 | 0,00053 | 0,021770 → 0,021773 | +0,0114% |
| Limpa | −0,00443 | −0,00457 | −0,000142 ± 0,000111 | 0,00078 | 0,021555 → 0,021557 | +0,0060% |
| Linear | +0,00049 | +0,00034 | −0,000140 ± 0,000113 | 0,00080 | 0,021665 → 0,021666 | +0,0062% |
| Não linear | +0,00399 | +0,00378 | −0,000214 ± 0,000120 | 0,00085 | 0,021667 → 0,021667 | +0,0012% |
| Halo | −0,00928 | −0,00945 | −0,000167 ± 0,000106 | 0,00075 | 0,021422 → 0,021422 | +0,0039% |
| Degrau | −0,00278 | −0,00293 | −0,000147 ± 0,000102 | 0,00072 | 0,021585 → 0,021586 | +0,0053% |
| Aditiva | −0,06306 | −0,06319 | −0,000131 ± 0,000105 | 0,00074 | 0,020483 → 0,020484 | +0,0065% |

A distribuição de ΔÂ é assimétrica. No limpo os percentis 2,5 e 97,5 são −0,00267 e +0,00039. Com apenas 50 simulações, a cauda empírica é pouco resolvida. Tampouco há correção para a descoberta inicial no mesmo céu. A cobertura nominal com 18 foi 70% nos gaussianos, 60% nos limpos e 6% na aditiva. A projeção adicional pouco muda a diluição por intrusos. No recorte Sul, parte da resposta de famílias com densidade média regional diferente entra pela taxa fixa. Para medir o custo incremental, a referência apropriada é a diferença pareada dentro de cada recorte.

A maior diferença absoluta frente a C2 nos 351 ajustes de 16 da área completa foi 2,13 × 10⁻¹² ou menos. [Ajustes individuais](../saidas/c6/projecao.csv) · [Duas áreas, larguras, cobertura e erros](../saidas/c6/resumo_projecao.csv)

## 3. Injeção com forma e amplitude observadas

**A projeção de 18 reduz o viés residual de seleção por um fator de 2,9 na área completa para a forma suave. Sobra +0,00436 ± 0,00036 em Â.** Com uma resposta por células, sobra +0,00643 ± 0,00050. O GAM 18 absorve quase toda a primeira injeção, mas seu próprio ajuste já aumenta Â nos limpos.

### 3.1 Construção

Separei a amostra do Sul pela mediana global m_z = 18,793865, usando o catálogo e os cortes de C3. Medi as duas densidades em quintis de área de P10 r e z. Em cada classe ajustei uma taxa cujo logaritmo é a soma de duas splines lineares, com nós na média de seeing de cada quintil e caudas constantes. Resolvi as nove equações independentes que igualam as contagens esperadas às observadas nas duas margens de cinco quintis. No segundo cenário usei diretamente as taxas nas 25 células de r × z. Ambos reproduzem por construção as duas curvas marginais de densidade e fração fraca. O segundo incorpora degraus e flutuações das células.

Em cada um dos 50 céus lognormais limpos, dividi cada contagem com sorteio binomial pela fração fraca global do Sul. Para cada classe, dividi a taxa estimada pela taxa média da classe para obter F. Retive objetos com probabilidade min(1,F) e acrescentei uma Poisson independente de média igual à intensidade limpa da classe vezes max(F−1,0), usando o δ do mesmo céu. Mantive o restante da área intacto. As duas classes compartilham δ e o mesmo viés cosmológico. A marca de brilho testa a mudança de composição das contagens. A seção 5 propaga separadamente as janelas de redshift.

Nos dados, Q5−Q1 dá 100 Δ ln ρ = 10,12 em r e 10,22 em z. A fração fraca muda −1,63 e −1,43 pp. Na média dos céus com resposta suave, recuperei 10,10 ± 0,15 e 10,27 ± 0,14, com −1,616 ± 0,023 e −1,432 ± 0,020 pp. A forma medida pode incluir estrutura real e diferenças entre campanhas. O exercício condiciona a injeção a todo esse sinal e testa a robustez à forma assumida.

### 3.2 Recuperação

Ajustei o GAM 18 em NSIDE 256 com as cinco dobras em blocos 8 de C3, treino em três, uma reservada e uma para teste. Para cada céu dividi as contagens por sua previsão fora do treino, preservando o total do Sul. Somei em NSIDE 32 e integrei apenas o monopolo para os pesos. As projeções usam as contagens originais. Mantive N fiducial como em C2 para todos, portanto o GAM inclui qualquer alteração de ruído que o estimador de pesos deixa sem modelar.

A coluna de controle mede o método no limpo menos o limpo sem ajuste. As duas seguintes medem o acréscimo da seleção sobre o mesmo método no limpo, com pareamento por céu. A última é o viés absoluto frente a A = 1 no cenário suave. A soma do controle e do acréscimo dá o desvio frente ao limpo sem ajuste.

| Área e método | Controle limpo | Injeção suave ± EP | Injeção em células ± EP | Viés absoluto suave ± EP |
|---|---:|---:|---:|---:|
| Completa, bruto | 0 | +0,03100 ± 0,00090 | +0,03101 ± 0,00106 | +0,02674 ± 0,00391 |
| Completa, projeção 16 | −0,00017 | +0,01283 ± 0,00059 | +0,01480 ± 0,00074 | +0,00841 ± 0,00382 |
| Completa, projeção 18 | −0,00032 | +0,00436 ± 0,00036 | +0,00643 ± 0,00050 | −0,00021 ± 0,00368 |
| Completa, GAM 18 | +0,01185 | +0,00052 ± 0,00032 | +0,00283 ± 0,00041 | +0,00812 ± 0,00371 |
| Sul, bruto | 0 | +0,04197 ± 0,00120 | +0,04245 ± 0,00142 | +0,03918 ± 0,00486 |
| Sul, projeção 16 | −0,00025 | +0,01525 ± 0,00075 | +0,01827 ± 0,00097 | +0,01221 ± 0,00459 |
| Sul, projeção 18 | −0,00045 | +0,00672 ± 0,00047 | +0,00964 ± 0,00068 | +0,00349 ± 0,00443 |
| Sul, GAM 18 | +0,01591 | +0,00044 ± 0,00042 | +0,00365 ± 0,00055 | +0,01356 ± 0,00446 |

Na área completa, contra o limpo bruto, a resposta total à injeção suave é +0,00404 ± 0,00041 com projeção 18 e +0,01237 ± 0,00051 com GAM 18. Frente ao orçamento de 0,00518 de C2, o resultado da projeção depende da forma. Em células a resposta total sobe a +0,00611 ± 0,00056. O valor absoluto próximo de zero na forma suave inclui cancelamento com o desvio da realização média limpa. Recomendo manter o teste em células como condição de robustez.

[Taxas e quintis](../saidas/c6/injecao_mapas.npz) · [Curvas de dados e simulações](../saidas/c6/curvas_injecao.csv) · [Ajustes por céu](../saidas/c6/injecao.csv) · [Resumo e coberturas](../saidas/c6/resumo_injecao.csv)

## 4. Coeficientes regionais com regularização

**Há ganho dentro de DES quando o treino contém parte de DES. A extrapolação para DECaLS continua ruim.** A hierarquia permite medir quanta informação emprestar de outras regiões. Ela não produz informação sobre a resposta local de uma campanha ausente.

Usei uma regressão linear da densidade relativa com coeficiente βᵣ = β + uᵣ por atributo e região. Priors gaussianos independentes, β com desvio 0,05 e uᵣ com desvio τ = 0,01, em unidades de uma dispersão do atributo no treino. Fixei esses valores para a comparação e variei τ entre 0,003 e 0,03. A referência comum usa τ = 0. O ajuste separado tem prior de desvio 0,05 por região sem compartilhar informação. São escolhas de regularização, sem estimação de hiperparâmetros com o teste.

Resolvi o máximo a posteriori por mínimos quadrados com precisão 4,31 f por pixel, média livre por origem e mapas centrados dentro da região. Usei somente o Sul de treino para a escala dos extras. No Norte os coeficientes de visita não são observáveis e a comparação local usa os 16 mapas. Impus o piso de 0,05 da regressão de C3 e normalizei a resposta por área no destino. Para transferência de uma origem preservei o centro da origem como em C3. Com duas origens usei o centro dos atributos do destino, sem usar contagens dele para o ajuste. Nas transferências, a região inteira ficou de fora e a dobra 0 das origens também. Um destino ausente recebe uᵣ = 0. Com uma única origem a divisão entre inclinação comum e desvio decorre do prior. Por isso também fiz o teste com duas origens e o teste em blocos com as três regiões representadas.

### 4.1 Transferência direta

O controle sem prior reproduz a regressão linear de C3, seção 1.4. A pontuação é relativa ao uniforme. χ² agrega os 30 extras no destino. A perda compara médias do pseudo-Cℓ em 2–9 nos mesmos dez nulos de C3, reajustando os modelos em cada céu. Usei transformação harmônica até ℓ = 12 apenas para medir essa banda. Perda negativa significa potência adicionada.

| Origem → destino | Mapas | Pontuação sem prior → hierarquia | χ² extras sem prior → hierarquia | Perda sem prior → hierarquia |
|---|---:|---:|---:|---:|
| DES → DECaLS | 16 | −264 → +49 | 3.472 → 3.134 | −181% → −156% |
| DES → DECaLS | 18 | −14.541 → −12.848 | 60.323 → 51.771 | −173% → −150% |
| DES → DECaLS | 46 | −24.726 → −22.988 | 111.144 → 98.200 | −319% → −277% |
| DECaLS → DES | 16 | −77 → −69 | 11.592 → 11.533 | −31% → −29% |
| DECaLS → DES | 18 | +1.029 → +995 | 7.028 → 7.097 | −33% → −30% |
| DECaLS → DES | 46 | +1.169 → +1.140 | 7.053 → 7.035 | −54% → −49% |

Em DES → DECaLS, passar de 16 a 46 custa 23.037 pontos com hierarquia, ante 24.462 sem prior. No sentido inverso o ganho é 1.209, ante 1.246. A perda nula com 46 em DECaLS tem EP de 108 pontos percentuais. Mesmo considerando o ruído de dez nulos, o χ² real e a pontuação contraindicam essa transferência.

Com as outras duas regiões no treino, o ajuste hierárquico de 18 contra o comum regularizado perde 6.225 ± 504 pontos em DECaLS e ganha 214 ± 33 em DES. No Norte, com 16, a diferença é −8 ± 23. Incorporar o Norte ajuda a ancorar os atributos de coadd, mas a resposta das visitas continua vindo de apenas uma campanha sulista.

### 4.2 Blocos com as três regiões no treino

Preservei os pais 8 de C3 no Sul e atribuí a mesma dobra aos filhos do Norte em pais de fronteira. Por dobra, treinei em três partes e reservei uma além do teste. Os EP de pontuação excluem um pai por vez com previsões fixas. Os EP de potência usam a razão das médias pareadas dos dez céus.

| Destino | Mapas | Pontuação comum → hierarquia | Ganho ± EP | Perda comum → hierarquia ± EP |
|---|---:|---:|---:|---:|
| Norte | 16 | 323 → 357 | +34 ± 41 | 7,4% → 17,0 ± 5,3% |
| DECaLS | 18 | 1.033 → 1.131 | +98 ± 68 | 7,4% → 15,8 ± 5,1% |
| DES | 18 | 1.543 → 2.966 | +1.423 ± 288 | 8,2% → 26,8 ± 5,1% |
| DECaLS | 46 | 1.112 → 1.324 | +212 ± 81 | 15,8% → 23,6 ± 5,4% |
| DES | 46 | 1.617 → 3.428 | +1.811 ± 294 | 13,3% → 35,8 ± 5,0% |

Em DES com 18, τ = 0,003 ainda ganha 915 ± 148 pontos e remove 18,8 ± 4,8% do nulo. Com τ = 0,03 o ganho estabiliza em 1.420 ± 346 e a perda sobe a 30,6%. A regressão separada ganha 1.391 ± 352 e remove 30,8%. O compromisso favorece regularização forte para estudar a dependência regional. Evitaria usar esses pesos em ℓ baixo sem calibrar sua resposta.

[Pontuações e perdas por configuração](../saidas/c6/regioes.csv) · [Coeficientes efetivos por dobra](../saidas/c6/coeficientes.csv) · [Comparação dos priors](../saidas/c6/figuras/regioes.png)

## 5. Composição como termo de espectro

**No Sul, só a mudança de fração fraca gera ΔÂ ≈ +0,000012 e Δf_NL efetivo ≈ +0,0006 na resposta em pixels.** Quando permito mudar toda a distribuição de photo-z e sua dispersão, obtenho +0,000096 e +0,0027. Esses termos são pequenos em relação aos erros estatísticos nominais. O cálculo isola n(z) com viés de galáxias fixo. Não estabelece limite para uma diferença de viés entre populações.

### 5.1 Da fração à janela

Recalculei nos quintis de área do P10 z as distribuições dos objetos ponderados pelo boosting 46 fora do treino de C3. Assim reproduzi o contraste solicitado de −1,4355 ± 0,2328 pp. Usei esses pesos para caracterizar a população remanescente. Na resposta em pixels mantive a projeção de 18 da seção 2. É um cenário de densidade corrigida com a composição observada, sem aplicar dois ajustes de densidade em sequência.

Usei a calibração de C3, seção 2.4. Em 36 células de photo-z e dispersão, o histograma de espectros fora do treino é suavizado e ajustado às margens da amostra e à distribuição Iron do Sul. Repeti com 12 células de photo-z. A referência p₀(z) é a média de área das cinco janelas normalizadas. Comparei duas hipóteses.

1. **Só fração fraca.** Estimei janelas médias das classes fraca e brilhante com a calibração acima. Para a fração f_q no quintil q e a média de área f̄, usei p_q = p₀ + (f_q − f̄)(p_fraca − p_brilhante). Como teste independente da divisão por photo-z, calibrei diretamente duas distribuições com 95.361 espectros de brilhantes e 57.821 de fracas. Reajustei essas duas linhas à mesma margem Iron e à fração de área integrada em cada exclusão de bloco.
2. **Mudança completa observável.** Recombinei as distribuições condicionais pelas frequências de todas as células em cada quintil. Essa variação inclui a mudança de fração. Os dois cenários devem ser tratados como alternativas, pois somá-los contaria parte do efeito duas vezes.

Para cada par q,r usei a resposta fracionária de Limber

$$
B_\ell^{qr} =
\frac{\sum_i p_{qi}p_{ri} K_{\ell i}}{\sum_i p_{0i}^2 K_{\ell i}}-1,
\qquad K_{\ell i} = \frac{H(z_i)}{c\,\chi_i^2}
P_{\rm lin}\!\left(\frac{\ell+1/2}{\chi_i},z_i\right).
$$

São massas em bins iguais de Δz = 0,02. Usei CAMB linear, PLANCK18 e viés comum b = 2 como nos mocks. Multipliquei B pelo Cℓ fiducial de C1, que já inclui sua janela de pixel. Assim Limber entra na **variação relativa**. A aproximação continua frágil em baixos multipolos, especialmente para diferenças entre janelas estreitas, como discutem [LoVerde e Afshordi](https://arxiv.org/abs/0809.5112).

### 5.2 Duas formas de propagar o termo

**Em pixels, estimativa principal.** Para A usei S de C2. Para f_NL efetivo usei a derivada local de `src.mocks.teoria` em zero, restrita a 2 ≤ ℓ ≤ 30, mantendo A livre com a informação de toda a faixa. A derivada de ln Cℓ é 2(∂b/∂f_NL)/b, com resposta universal proporcional a (b−1)/(k² T D), δ_c = 1,686 e z efetivo 0,46997. Essa parametrização aproxima a dependência de escala de [Dalal et al.](https://arxiv.org/abs/0710.4560). O resultado é a amplitude equivalente do padrão angular, sem ajuste de bispectro.

Com P a precisão após marginalizar monopolo e 18 mapas, Dᵢ a derivada da covariância para cada parâmetro e ΔS o termo espacial, calculei

$$
F_{ij}=\tfrac12\mathrm{Tr}(P D_i P D_j),\qquad
b_i=\tfrac12\mathrm{Tr}(P D_i P\,\Delta S),\qquad
\Delta\theta=F^{-1}b .
$$

O sinal corresponde ao deslocamento esperado **ao omitir** ΔS. Para construir o traço, agrupei os pares de pixels por separação e por par de quintis. Para separações de até 4° somei os filhos em 256 com as áreas e quintis individuais. Mais longe usei centroides, frações de área por quintil e janela de disco, como na covariância de C2. As grades de interpolação têm 65.537 pontos. Substituir o termo pelas duas derivadas recuperou as quatro entradas de F com erro relativo máximo de 1,1 × 10⁻¹³. É um teste numérico da propagação, sem validar as hipóteses físicas.

**Em pseudo-Cℓ, verificação por escala.** Calculei as 15 máscaras cruzadas a partir das cinco máscaras de área e usei o acoplamento de modos do tipo [MASTER](https://arxiv.org/abs/astro-ph/0105302) por quadratura de Legendre. A previsão é t_ℓ = Σ_{q≤r,L} M^{qr}_{ℓL} C_L B_L^{qr}. As matrizes incluem a multiplicidade dos pares e a normalização pela média da máscara total ao quadrado. Usei L até 767, saída até 200. Esta via usa covariância gaussiana diagonal aproximada, fração efetiva de céu e ruído de Poisson. Dispensa a projeção em pixels, servindo de verificação da sensibilidade ao estimador e à faixa de multipolos.

| ℓ | tℓ / sinal em partes por milhão, só fração | Mudança completa em partes por milhão |
|---:|---:|---:|
| 2 | −8,79 | +109,89 |
| 10 | +2,89 | +93,00 |
| 30 | +2,47 | +85,10 |
| 100 | +3,71 | +106,04 |
| 200 | +6,62 | +129,23 |

O contraste local de cerca de −0,49% em C₁₀₀ da rodada 3 compara dois extremos. Na média de área a contribuição linear tende a cancelar e o efeito global da distribuição completa aqui é +0,0106% em ℓ = 100. As máscaras diferentes por quintil impedem cancelamento exato.

### 5.3 Deslocamentos e incerteza

Os erros após ± vêm da exclusão de um dos 353 pais NSIDE 8 por vez, mantendo geometria, cortes e pesos fixos. As primeiras quatro linhas mantêm também a calibração condicional fixa. Na última refiz a calibração espectroscópica por classe. As colunas de A estão em milionésimos de amplitude. Na coluna conjunta de A, f_NL também varia.

| Janela na resposta em pixels | 10⁶ ΔÂ, f_NL fixo | 10⁶ ΔÂ conjunto | Δf_NL efetivo conjunto |
|---|---:|---:|---:|
| Só fração, photo-z e dispersão | +11,63 ± 2,70 | +11,51 ± 2,68 | +0,00059 ± 0,00011 |
| Só fração, photo-z | +5,40 ± 1,45 | +5,28 ± 1,43 | +0,00061 ± 0,00009 |
| Completa, photo-z e dispersão | +96,36 ± 34,94 | +95,83 ± 34,90 | +0,00270 ± 0,00047 |
| Completa, photo-z | +50,59 ± 26,20 | +50,14 ± 26,14 | +0,00225 ± 0,00048 |
| Só fração, espectros por brilho | +20,84 ± 5,98 | +20,58 ± 5,95 | +0,00131 ± 0,00017 |

A escala estatística de Fisher é σ(A) = 0,02498 com f_NL fixo e, no ajuste conjunto, σ(A) = 0,02543 e σ(f_NL) = 24,04. A maior resposta conjunta da tabela representa cerca de 0,004σ em A e 0,00011σ em f_NL. Mesmo o sinal do pequeno efeito pode mudar com o estimador. Em pseudo-Cℓ com A livre e faixa 2–30, a resposta principal é −0,00056 ± 0,00008 em f_NL só pela fração e +0,00097 ± 0,00071 com a distribuição completa. Com 5–30, o último valor passa a +0,00236 ± 0,00097. Os erros de jackknife não incluem escolha de calibração, aproximação de Limber, estrutura maior que os blocos, seleção espectroscópica, magnificação ou diferença de viés das galáxias. A contribuição quadrática também pode ser elevada por ruído amostral. A correção de viés de jackknife reduz o ΔÂ conjunto principal completo de 95,83 para 88,43 milionésimos.

### 5.4 Como marginalizar

Para um vetor de pseudoespectros com a normalização acima, use o modelo m + αt + ε, com t em unidades absolutas de Cℓ, α gaussiano de média a e desvio s, e ε gaussiano independente com covariância J das réplicas. A média marginal é m + a t e a covariância é C + J + s² t tᵀ. A função [marginalizar](../src/seeing/espectro.py) implementa essa operação. Escolher a = 1 centraliza a previsão na estimativa medida. O desvio s permite testar incerteza adicional de normalização, por exemplo s = 1 como análise de sensibilidade. Evitar duplicar J se a covariância de entrada já incluir a calibração. Para bandas, aplicar a mesma matriz de binagem ao termo e aos dois lados de J.

O [arquivo principal](../saidas/c6/termo_principal_completo.npz) contém `delta`, `cov`, `replicas`, `base`, `ell`, `B` e `pares`. Para a fração isolada use [o termo de brilho](../saidas/c6/termo_principal_fracao.npz) ou [o controle espectroscópico](../saidas/c6/termo_espectros.npz). Em pixels, [resposta.npz](../saidas/c6/resposta.npz) armazena T já multiplicado por Cℓ. Contrair T com B nos eixos de par e multipolo e resolver com F reproduz a estimativa conjunta. Todas essas janelas são específicas do Sul e do bin 1.

[Figura por escala](../saidas/c6/figuras/espectro.png) · [Termos e EP](../saidas/c6/termos.csv) · [Janelas](../saidas/c6/janelas.npz) · [Acoplamento](../saidas/c6/mascaras.npz) · [Resposta em pixels](../saidas/c6/deslocamento_pixel.csv) · [Faixas em pseudo-Cℓ](../saidas/c6/deslocamento.csv) · [Controle por brilho](../saidas/c6/brilho.csv)

## 6. Reprodução e verificações

Executar na raiz do projeto, em ordem, com a mesma árvore de dados, os 50 mocks do bin 1, as saídas de referência de C2 e os atributos e pesos de C3. Os comandos abaixo mantêm os temporários no diretório desta rodada. As matrizes de diagonalização em `saidas/c6/cache/` são usadas pela injeção e pela resposta em pixels. Na execução desta rodada a etapa gaussiana interrompida foi retomada com `c6_projecao.py --gauss` depois de concluir as duas áreas lognormais. O comando sem opção calcula as duas partes.

```bash
set -e
mkdir -p saidas/c6/cache saidas/c6/figuras
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export TMPDIR="$PWD/saidas/c6/cache" MPLCONFIGDIR="$PWD/saidas/c6/cache" XDG_CACHE_HOME="$PWD/saidas/c6/cache"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B scripts/c6_plano.py
.venv/bin/python -B scripts/c6_selecao.py > saidas/c6/selecao.log
OPENBLAS_NUM_THREADS=2 .venv/bin/python -B scripts/c6_projecao.py
.venv/bin/python -B scripts/c6_injecao.py
.venv/bin/python -B scripts/c6_regioes.py
.venv/bin/python -B scripts/c6_espectro.py
OPENBLAS_NUM_THREADS=2 .venv/bin/python -B scripts/c6_resposta.py
.venv/bin/python -B scripts/c6_brilho.py
.venv/bin/python -B scripts/c6_figuras.py
.venv/bin/python -B scripts/c6_testes.py > saidas/c6/testes.log 2>&1
```

Os [sete testes](../saidas/c6/testes.log) passaram. Cobrem separação e enumeração dos pares, geometria e posto, 2.106 ajustes da projeção, 1.200 ajustes da injeção e seus controles, 93 configurações regionais, resposta nula das janelas idênticas, recuperação de Fisher e covariância de marginalização. A [implementação](../src/seeing/) e os scripts desta rodada usam somente os caminhos autorizados para escrita. As saídas e as quatro figuras ficam em [saidas/c6](../saidas/c6/).
