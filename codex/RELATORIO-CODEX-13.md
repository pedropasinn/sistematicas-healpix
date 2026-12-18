# Rodada 13 · Calibração da seleção inteira

**CF5 + I em 256 passou nos pontos em 4/4 famílias não aditivas.** A entrega completa da A100 confirmou o resultado da CPU em 64. O maior deslocamento pareado de A em 256 caiu de 0,104 para 0,061 σ_ref com I. O limite simultâneo de 95% foi 0,111 para o deslocamento e 0,450 para o viés absoluto. Só o primeiro fica abaixo de 0,2. O pacote C7 avalia CF5 sem o detector novo.

**A calibração depende das funções que o detector consegue distinguir.** Nos 512 novos pares poeira × seeing, os mesmos pesos deram auto de 0,547 ou 0,992 em 2–9 conforme o dicionário usado na calibração. Os modos regionais explicam essa diferença. Com eles, o cruzado ainda fica 2,63% alto. A calibração só nos nulos preserva melhor os limpos, mas extrapola quando a expansão é forte.

**Nos 1.280 céus externos, o transporte médio da quadrática de pixels passou por pouco a 95%.** O limite conjunto de 0,193 σ_ref fica abaixo de 0,2. Ao congelar uma metade para uso na outra, os limites de 0,230 e 0,268 continuam inconclusivos.

**O sinal de 1% revela o custo de selecionar.** Em 210 dos 256 novos testes não houve ativação de CF5 nem expansão. Esses casos respondem por quase todo o excesso de potência baixa. [Controle de concordância](#7-controle-exploratório-de-concordância-entre-partes)

[Figura da rodada](../saidas/c13/selecao.png) · [Entrega de 1.280 céus](#entrega-independente-dos-1280-céus) · [Reserva da seleção](#4-reserva-independente-da-seleção) · [Placar](#5-placar-e-decisão)

## Protocolo registrado antes dos testes

Parto do [detector da rodada 10](RELATORIO-CODEX-10.md). Em NSIDE 64 mantenho CF5, os 16 mapas, os 120 pares e as cinco partes de pais 8. Adiciono em uma segunda variante nove grupos de harmônicos reais, um por grau de 1 a 3 em cada região Norte, DECaLS e DES, com penalização maior. Calibro separadamente o máximo sobre todos os grupos e partes com os mesmos nulos de C10. A direção adversária continua sendo a senoide de frequência 23 projetada fora de Q. Não ofereço essa frequência.

- Gero 2.048 novos campos lognormais (43.000–45.047). Reservo os últimos 512 antes de ajustar I. Os 1.536 primeiros recebem cinco divisões por céu para predições fora da amostra. Todas as versões do mesmo campo ficam juntas. Além do ajuste exclusivamente nos limpos, testo uma calibração condicional com versões moduladas dos mesmos campos. Uso o prior largo, pares tanh aleatórios excluindo os três pares poeira × seeing do teste, e harmônicos regionais. Os nulos isolados medem falsos positivos, mas não garantem suporte para expansões fortes.
- Toda versão passa pelo detector e pela reestimação de CF5 no complemento de cada parte. O I é ajustado depois de medir a saída desse processo. Incluo como controles os pesos expandidos sem I e o mesmo I de C7 aplicado em C10. Trato auto e cruzado na mesma realização, reporto 2–9 e 80–129 e salvo as seis bandas. Avalio também a amplitude fatorial com σ_ref de C7. Os 50 testes históricos continuam fora do treino. Faço uma réplica da interação em campos e funções novos na reserva.
- No lote fechado reaplico a divisão e a régua de C10, com intervalo simultâneo de 95% para as três famílias de cada geometria. Dimensiono a certificação da quadrática diagonal propagando o erro da calibração e do teste separadamente. Distingo tamanho suficiente em expectativa e potência de decisão. O lote histórico serve como piloto.
- O pacote C7 fica intacto. A comparação com a A100 exige arquivos de validação identificados pela configuração da execução. A mudança de NSIDE também muda o observável e impede isolar efeito do dispositivo.

## 1. Lote fechado e tamanho da reserva

**A decisão muda com a metade usada para calibrar.** Na não linear, a quadrática de pixels dá +0,083 σ_ref no sentido original e +0,286 invertendo as metades. Em blocos o resultado vai de +0,068 a +0,311. A simetrização das duas previsões fora da amostra fica perto da borda de 0,2. Um lote calculado só a partir dos valores centrais originais seria otimista.

Reapliquei a rotina da rodada 10 aos 2.646 registros de interesse, descartadas 87 repetições concordantes. Há 160 sementes para cada combinação, exceto no boosting de pixels (81, 82 e 83 por família). O grafo tem só 2, 2 e 1. A referência continua sendo o pseudoespectro médio das quatro bandas em 2 ≤ ℓ < 10 do limpo bruto pareado, em unidades do desvio padrão na calibração. A tabela usa I diagonal treinado nos limpos. Cada limite cobre as três famílias de um método e geometria, com 3.000 reamostragens das duas metades.

| Método | Geometria | Limpo | Não linear | Halo | Maior módulo, limite 95% |
|---|---|---:|---:|---:|---:|
| Linear | Pixels | −0,016 | +1,105 | +0,023 | 1,425 |
| Linear | Blocos 8 | −0,042 | +1,071 | −0,011 | 1,393 |
| Quadrática | Pixels | −0,079 | +0,083 | −0,070 | 0,298 |
| Quadrática | Blocos 8 | −0,098 | +0,068 | −0,093 | 0,333 |
| Boosting | Pixels | −0,037 | −0,320 | −0,248 | 1,331 |
| Boosting | Blocos 8 | −0,111 | −0,774 | +0,146 | 1,073 |

O boosting completo de blocos falha na não linear (−0,774 ± 0,130). A correção afim deixa −0,806 ± 0,136. A quadrática é a única que passa nos pontos nas duas geometrias. Nenhuma demonstrou equivalência conjunta a 95%.

### Dois desenhos e duas perguntas

No desenho original, R é congelado numa metade e aplicado à outra. O erro do limpo e o das duas versões contaminadas têm uma grande componente comum. Para a quadrática na não linear, os EP da calibração e do teste são respectivamente 0,065 e 0,085 em pixels, 0,071 e 0,088 em blocos. Com 80 nulos fixos, mesmo infinitos testes deixam meias larguras estimadas de 0,130 e 0,141. Isso já supera as folgas de 0,117 e 0,102. Aumentar só o teste não basta quando se propaga o erro de R.

No desenho pareado, troco os lados de calibração e teste e faço a média das duas estimativas. Cada céu é corrigido por um R calculado sem ele. Reamostro dentro de cada metade, mantendo as versões de uma semente juntas e refazendo os dois ajustes em 5.000 réplicas. O desvio na não linear é +0,184 ± 0,029 [0,124, 0,245] em pixels e +0,189 ± 0,030 [0,128, 0,251] em blocos, com faixas simultâneas. O procedimento elimina em primeira ordem o erro comum da calibração e do limpo. Mede **transporte médio**. Como o erro no nulo cancela em primeira ordem por construção, não certifica o desempenho de uma determinada calibração congelada em nulos externos.

### Planejamento a 95%

Usei as influências das médias por banda de X limpo e Y mitigado, da razão R e do desvio padrão de referência. Para R = média(Y limpo mitigado) / média(X), a variação de log R é a diferença das duas observações divididas por suas respectivas médias. Propaguei essa variação por Y/R. Com metades independentes, somo as covariâncias das influências de calibração e teste divididas por seus tamanhos. Para a estimativa cruzada, uso a covariância da **soma** das duas influências na mesma semente. Em 120 mil sorteios normais conjuntos, h é o percentil 95 do maior erro em módulo. Certifico se máximo observado + h < 0,2 e refuto se máximo observado − h > 0,2.

Os tamanhos abaixo são aproximações. Em metades independentes, N é o número **de teste** e exige outros N de calibração. No desenho cruzado, N é o **total** de sementes. O centro original usa os efeitos e variâncias da divisão de C10. O cenário piloto estima as médias de população e as covariâncias com os 160 céus, incluindo R dos 160, apenas para dimensionar. O efeito piloto na não linear é 0,173 ± 0,025 e 0,179 ± 0,025. Sua incerteza abrange 0,2. A coluna central fixa o efeito observado no valor suposto. As outras integram a flutuação de um novo lote.

| Cenário | Geometria | N central | N para 80% de decisão | N para 90% |
|---|---|---:|---:|---:|
| Certificar, original independente | Pixels | 268 | 669 | 823 |
| Certificar, original independente | Blocos | 404 | 843 | 1.052 |
| Certificar, piloto independente | Pixels | 5.456 | 10.957 | 14.558 |
| Certificar, piloto independente | Blocos | 9.778 | 19.545 | 25.966 |
| Certificar transporte cruzado, piloto | Pixels | 545 | 1.113 | 1.490 |
| Certificar transporte cruzado, piloto | Blocos | 872 | 1.774 | 2.385 |
| Refutar desvio de 0,30, independente | Pixels | 388 | 774 | 1.026 |
| Refutar desvio de 0,30, independente | Blocos | 437 | 875 | 1.164 |

**Pedido enviado ao Claude e entregue pelo tuios.** Pedi só 1.280 novos céus pareados em pixels, sementes 210–1.489, com a quadrática nas três famílias, em CPU e sem ocupar a A100. A divisão nova tem 640 por metade e semente de partição 130112. O lote é informativo para transporte se o piloto representar a população. Se o efeito real estiver ainda mais perto de 0,2, poderá continuar inconclusivo. Não solicitei dezenas de milhares de céus para certificar a calibração congelada.

O [pacote retomável](../saidas/c13/c13_colab.zip) calcula as matrizes de Gram por dobra e resolve as três regressões de uma vez. A mudança de padronização preserva o espaço de constante, termos lineares e quadrados individuais. Conferi as 12 bandas das três famílias nas sementes 50–52 contra o Colab a 10⁻⁶ relativo e 10⁻¹² absoluto. O lote novo é externo a essas verificações.

[Manifesto](../saidas/c13/lote/manifesto.csv) · [Placar completo](../saidas/c13/lote/placar_pesos.csv) · [Influências](../saidas/c13/piloto.csv) · [Tamanhos e potência](../saidas/c13/poder.csv) · [Troca em pixels](../saidas/c13/transporte_aleatorias.csv) · [Troca em blocos](../saidas/c13/transporte_blocos_8.csv)

### Entrega independente dos 1.280 céus

**O transporte simétrico passou a 95% por uma margem de 0,0069 σ_ref. A calibração em sentido único continuou inconclusiva.** Recebi as 1.280 sementes previstas. Conferi identificadores, famílias, formas, finitude e unicidade dos espectros limpos. Reproduzi localmente todas as bandas das sementes 210, 849 e 1.489 com as tolerâncias do piloto. O teste usa exclusivamente o lote novo. Cada metade define sua própria escala, 1,18468 e 1,21390 × 10⁻⁵. Reamostrei 5.000 vezes, mantendo o emparelhamento e a divisão 640/640.

| Sentido em pixels | Limpo | Não linear | Halo | Limite simultâneo |
|---|---:|---:|---:|---:|
| Primeira metade calibra | −0,0125 ± 0,0333 | +0,1555 ± 0,0364 | −0,0151 ± 0,0332 | 0,2299 |
| Segunda metade calibra | +0,0119 ± 0,0327 | +0,1951 ± 0,0358 | +0,0055 ± 0,0327 | 0,2678 |
| Média simétrica | −0,0003 ± 0,0010 | **+0,1753 ± 0,0091** | −0,0048 ± 0,0030 | **0,1931** |

A faixa simultânea na não linear é [0,1574, 0,1931]. O excesso é detectável mesmo passando pelo orçamento. Nas cinco subdivisões de mil réplicas, a meia largura variou de 0,0173 a 0,0184. O cancelamento do erro comum no sentido simétrico foi grande. Para uma transferência aplicada uma única vez ao dado real, mantenho o veredito conservador dos sentidos individuais. Esta amostra estima melhor o efeito para dimensionar uma nova certificação. Não acumulei o piloto ao teste.

Com as covariâncias dos 1.280 e o centro simétrico de 0,1753, o [planejamento atualizado](../saidas/c13/poder_atualizado.csv) dá 5.536 testes para a fronteira central, **11.062 para 80% de chance de certificar** e 14.702 para 90%, mais igual número de nulos para calibrar. São números condicionais ao efeito estimado, muito sensíveis à pequena distância até 0,2. Preferiria reduzir o resíduo não linear antes de ampliar o lote nessa escala.

[Manifesto da entrega](../saidas/c13/entrega.csv) · [Resultados por sentido](../saidas/c13/sentidos.csv) · [Auditoria e sub-bandas](../saidas/c13/auditar.log)

## 2. O que a base regional consegue representar

A variante regional acrescenta 45 colunas aos 136 grupos originais. Em cada uma das três regiões uso 3 dipolos, 5 quadrupolos e 7 octupolos reais. O suporte em cada pixel pai é a fração de área dos filhos na região. Retiro a média regional antes de multiplicar pelo suporte e ortonormalizo dentro de cada grupo. O ajuste usa ridge 0,020 para os grupos regionais e 0,002 para os demais. Uso as probabilidades de cauda nominais de χ² com o tamanho do grupo para ordená-los. O corte de −2 log p vem do máximo empírico entre grupos e cinco partes, nos 1.280 nulos de C10, e sobe de 17,755 para 17,875. Continua a entrar no máximo um grupo em cada parte.

**O obstáculo na senoide é de representação.** Medi quanto da variância de F − 1 um oráculo poderia projetar, por área, na base após remover Q. O melhor grupo individual de harmônicos (DECaLS, ℓ = 3) explica 0,080%. O melhor dos mapas e pares (EBV × NOBS_Z) explica 0,257%. Mesmo liberando simultaneamente os 45 coeficientes espaciais junto com Q, o ajuste global explica apenas **0,518%**. O RMS relativo ficaria em 5,019%, ante 5,033% sem ajuste. Esse é um diagnóstico geométrico do ajuste linear global. A junção de cinco previsões espaciais pode gerar funções adicionais nas fronteiras.

Na prática, com ou sem os harmônicos, houve disparos em 5 dos 50 céus e em 7 das 250 partes. Apenas uma parte escolheu um harmônico, ℓ = 3 no Norte. O RMS foi 5,041% com mapas e 5,043% na extensão. O controle de C10 com a frequência 23 explicitamente disponível dava 0,981%. Aumentar a sensibilidade do detector de modos baixos não resolve essa diferença de suporte.

[Projeção por grupo](../saidas/c13/suporte.csv) · [Ajuste conjunto e seleções](../saidas/c13/suporte.log)

## 3. Como a calibração inclui a decisão

Ajustei as covariâncias dos escores nos campos de treino de C5. Os campos de C7 que definem os limiares são disjuntos do novo banco de I. Em cada parte, pontuação, escolha do grupo, ajuste dos coeficientes e reestimação do contexto usam só as contagens dos outros quatro quintos. O piso e a normalização por área são aplicados após juntar as partes. Nos 400 casos históricos em comum, os disparos de mapas coincidem com C10 e as amplitudes e RMS reproduzem os valores anteriores dentro das tolerâncias numéricas.

Cada um dos primeiros 1.536 campos tem quatro versões pareadas por desbaste e superposição de Poisson. São o limpo, o prior de sete componentes de C7 tratado como seleção multiplicativa, um produto de limiares em dois mapas sorteados entre 117 pares e uma combinação aleatória de um grupo regional. As duas últimas têm RMS sorteada de 1 a 7%, limitada para manter F ≥ 0,25. A réplica externa de poeira × seeing é gerada apenas nos 512 campos finais. O teste histórico de 5% permanece separado. Os três pares específicos de EBV × PSFSIZE estão disponíveis ao detector, mas ficam fora dos produtos sorteados para I.

Para cada dicionário comparo cinco saídas nas mesmas realizações.

1. Pesos expandidos sem correção estatística.
2. I antigo de CF5 com o contexto original, para reproduzir o erro de transporte.
3. I nos limpos, razão de médias de cada espectro após toda a seleção frente ao bruto, com deslocamento aditivo para A.
4. I nos limpos condicionado a dois eventos, CF5 ativo sem expansão ou expansão em alguma parte. A correção é identidade se nenhum ocorrer.
5. I integral com limpos e injeções. Atenuo os regressores de C7 pela fração de partes sem expansão. Acrescento frações com expansão por mapas e por harmônicos, cada uma também multiplicada pelo RMS estimado centrado e escalado em 4%, e 4s(1−s) para a fração total s de partes expandidas. Não entra a família verdadeira.

Nos dois ajustes condicionais resolvo os momentos de C7 com ridge equivalente a dez observações. Para os espectros, ajusto a diferença Y − X a X vezes a resposta linear nos regressores e divido por 1 mais a resposta prevista. Para A subtraio o deslocamento estimado. Treino um coeficiente por estatística. O cruzado com o campo latente só é conhecido em simulações e funciona como diagnóstico. I não altera F.

A validação cruzada externa divide os campos de ajuste em cinco grupos com semente 130113. Todas as versões de uma semente ficam do mesmo lado. Depois ajusto nos 1.536 e avalio na reserva de 512 e nos 50 históricos. Propago a incerteza dos coeficientes pela derivada das equações dos momentos com respeito ao peso de cada campo, somando as quatro versões antes da covariância. Acrescento a covariância pareada das razões de médias no teste. Os EP são condicionais a CF5, aos limiares, a σ_ref e ao I antigo. Para auto e cruzado juntos em 2–9 reporto o maior de |razão − 1| + 2,2414 EP, limite normal de Bonferroni de 95% para o par dentro de cada linha. Esse limite é uma distância de 1 em potência. A régua de 0,2 σ_ref da seção 1 está em outras unidades.

### Referência congelada para a comparação com a A100

O pacote C7 treina **CF5** em GPU. A linha de base correspondente é CF5 da [rodada 7](RELATORIO-CODEX-7.md), antes e depois de I, sem o detector. Os valores abaixo são CPU em NSIDE 64. A coluna de troca usa Â antes de I e a comparação próprio − outro de C7. Viés e troca estão em σ_ref. Auto e cruzado são razões de médias frente ao limpo pareado, em 2–9.

| Família | RMS de F | Troca | Viés antes de I | Viés com I | Auto com I | Cruzado com I |
|---|---:|---:|---:|---:|---:|---:|
| Limpa | 0% | 0 | −0,179 | −0,179 | 1,000 | 1,000 |
| Linear | 1,428% | −0,004 | +0,020 | −0,132 | 1,002 | 0,968 |
| Não linear | 0,921% | +0,009 | −0,065 | −0,159 | 0,975 | 0,987 |
| Halo | 0,733% | +0,017 | −0,099 | −0,147 | 0,993 | 1,005 |
| Degrau | 0,704% | +0,023 | −0,111 | −0,165 | 0,992 | 1,000 |
| Aditiva | 0,429% | +0,015 | −3,068 | −3,115 | 0,908 | 0,974 |

O [comparador](../scripts/c13_a100.py) lê a configuração, o resumo, as perdas nos nulos e, quando disponíveis, as amplitudes e bandas individuais de I. Testei o leitor com o ensaio local de três céus em 64, 96 campos de treino e 32 de limiar. Esses três céus não entram no placar. O programa exige a identificação CUDA para aceitar uma entrega externa como GPU.

### Suporte dos nulos e controle adicional

Congelei as duas respostas usando apenas os arquivos 43.000–44.535. Com mapas, 87 dos 1.536 nulos acionaram ao menos uma parte, **nenhum acionou as cinco**. Nos produtos de pares, 968 ativaram as cinco. Na extensão regional esses números foram 88, zero e 965. A calibração com nulos condicionada a disparos extrapola ao ser aplicada a expansões fortes.

O [banco de calibração](../saidas/c13/treino.csv) mostrou outra assimetria. Os modos regionais simulados disparam o detector só de mapas em 1.109 de 1.536 casos, mas o RMS residual é 3,59%, contra 1,12% com harmônicos. Antes de resumir a reserva, acrescentei uma ablação exploratória. Retiro as injeções regionais do ajuste de I, mantendo os mesmos pesos e repetindo a avaliação nos mesmos céus. Assim posso verificar se um contaminante ausente do dicionário distorce a correção aprendida para os demais. Mantenho a versão com as quatro famílias como análise principal.

## 4. Reserva independente da seleção

**Os pesos coincidiram nas 512 interações, mas o auto corrigido foi 0,547 com I treinado só com a base de mapas e 0,992 com I da base regional.** Cada interação acionou as cinco partes, sempre com a mesma escolha nas duas variantes. A diferença pareada de auto foi +0,446 ± 0,009. Como o evento observado, F estimado e o céu são os mesmos, a divergência vem dos coeficientes de I.

### Onde a transferência se perde

Em mapas, a calibração mistura expansões de origens diferentes. Na reserva de modos baixos o detector acionou em 370/512, mas o erro de F ainda era 3,609%. O auto bruto após os pesos fica alto. O ajuste aprende a reduzi-lo sempre que vê ativações parecidas, inclusive nas interações em que F já está bem recuperado. Ao retirar **somente as injeções regionais da calibração**, mantendo os pesos de mapas da réplica, o auto sobe de 0,547 para 0,986. Quando os harmônicos entram no estimador, o mesmo problema diminui porque os modos regionais ganham parâmetros próprios e uma indicação de ativação separada.

Na validação cruzada dos 1.536 campos, esse comportamento já era visível. Com I integral só de mapas, os autos de outros pares e dos modos baixos ficaram em 0,682 e 1,620. Na reserva externa ficaram em 0,685 e 1,642. Com a extensão regional, os valores cruzados entre dobras de treino foram 1,024 e 1,047, e na reserva 1,033 e 1,047. A falha se repete fora do ajuste.

### Interação de 5% em 512 campos novos

O RMS estimado de F é 0,984 ± 0,011% em ambas as variantes. Nenhuma função precisou reduzir a amplitude nominal. ΔA é a diferença pareada em σ_ref = 0,019164. As duas razões usam os mesmos céus limpos brutos. O limite conjunto cobre auto e cruzado em 2–9 dentro da linha, sem ajuste por procura entre métodos.

| Base e calibração | ΔA | Auto 2–9 | Cruzado 2–9 | Limite conjunto 95% |
|---|---:|---:|---:|---:|
| Ambas, sem I | +0,1038 ± 0,0052 | 1,0113 ± 0,0028 | 0,9885 ± 0,0014 | **1,75%** |
| Ambas, I antigo | −0,0268 ± 0,0057 | 1,0759 ± 0,0031 | 1,0648 ± 0,0020 | 8,28% |
| Mapas, I integral | −0,6040 ± 0,0186 | 0,5469 ± 0,0090 | 1,0693 ± 0,0048 | 47,33% |
| Mapas, retirando modos baixos de I | −0,0411 ± 0,0068 | 0,9863 ± 0,0045 | 1,0256 ± 0,0026 | 3,15% |
| Regional, I só nos limpos | +0,0983 ± 0,0052 | 1,0144 ± 0,0028 | 0,9907 ± 0,0014 | 2,08% |
| Regional, limpos por ativação | +0,0216 ± 0,0082 | 1,0493 ± 0,0067 | 1,0174 ± 0,0046 | 6,44% |
| Regional, I integral | −0,0388 ± 0,0069 | 0,9925 ± 0,0046 | 1,0263 ± 0,0026 | 3,22% |

O I regional integral reduz o excesso de 7,59% no auto para um déficit de 0,75%, mas o cruzado continua **2,63 ± 0,26% alto**. Em 80–129, auto 1,00001 ± 0,00019 e cruzado 1,00011 ± 0,00008. Nos 50 históricos, o auto em 2–9 passou de 1,0699 com I antigo a 0,9919 ± 0,0081 com o novo, e o cruzado de 1,0613 a 1,0287 ± 0,0042. Os pesos sem I têm o menor desvio conjunto na réplica. Não há uma vitória uniforme de calibrar.

### Custo em limpos e resposta aos modos baixos

Nos 512 nulos, ambas as buscas acionaram em 32 céus (6,25%, intervalo de Wilson de 95% de 4,46% a 8,69%) e 37 das 2.560 partes. Dois céus entraram e dois saíram. Três escolheram algum harmônico. O RMS de F passou de 0,053% para 0,055%, diferença pareada de +0,0015 ± 0,0032 ponto percentual. Nos modos baixos injetados, a redução foi de 3,609% para 1,105%, ou **2,504 ± 0,073 pontos percentuais**. A extensão acionou em 466 céus e usou harmônicos em 459.

| Base regional, limpos | ΔA | Auto 2–9 | Cruzado 2–9 | Limite conjunto 95% |
|---|---:|---:|---:|---:|
| Sem I | +0,0059 ± 0,0012 | 0,99778 ± 0,00084 | 0,99834 ± 0,00050 | 0,410% |
| I só nos limpos | +0,0003 ± 0,0014 | 1,00084 ± 0,00099 | 1,00060 ± 0,00063 | 0,306% |
| Limpos por ativação | +0,0007 ± 0,0007 | 1,00016 ± 0,00083 | 1,00020 ± 0,00049 | **0,203%** |
| I integral | −0,0051 ± 0,0011 | 0,99421 ± 0,00133 | 0,99990 ± 0,00042 | 0,878% |

Condicionar nos disparos funciona bem nos limpos. Transportar a mesma correção para disparos de sinal forte leva a erro de 4,93% no auto da réplica. Com I integral, a perturbação em limpos na banda alta é pequena, auto 0,999964 ± 0,000013 e cruzado 0,999991 ± 0,000006. A perda de 0,58% no auto baixo mostra o preço da mistura de injeções.

| Outros testes com I regional integral | ΔA | Auto 2–9 | Cruzado 2–9 | Limite conjunto 95% |
|---|---:|---:|---:|---:|
| Prior amplo, 512 | −0,0044 ± 0,0064 | 0,9968 ± 0,0050 | 0,9931 ± 0,0030 | 1,44% |
| Outros pares, 512 | +0,0315 ± 0,0067 | 1,0335 ± 0,0074 | 0,9984 ± 0,0035 | 5,00% |
| Harmônicos, 512 | +0,0203 ± 0,0061 | 1,0467 ± 0,0090 | 0,9988 ± 0,0045 | 6,69% |
| Ortogonal, 50 | +2,5078 ± 0,0546 | 1,0003 ± 0,0093 | 0,9979 ± 0,0036 | 2,12% |

Nos harmônicos, o cruzado era 0,9220 sem I. A calibração recupera a média do cruzado, mas sobra potência no auto. Na ortogonal, o par em 2–9 é próximo de um e A falha por mais de 2,5 σ_ref. É uma frequência fora dos modos procurados e o auto em 80–129 ainda dá 1,00640 ± 0,00056. A banda mais baixa isolada é insuficiente para diagnosticar esse contaminante.

[Resumo com EP de calibração e covariância](../saidas/c13/resumo.csv) · [Céus](../saidas/c13/ceus.csv) · [Seis bandas](../saidas/c13/bandas.csv) · [Comparações pareadas](../saidas/c13/contrastes.csv) · [Validação cruzada](../saidas/c13/cruzado.csv) · [Médias cruzadas](../saidas/c13/cv_medias.csv) · [Figura](../saidas/c13/selecao.png)

## 5. Placar e decisão

| Método | Teste | Resultado | Limitação decisiva |
|---|---|---|---|
| Projeção 18, [C6](RELATORIO-CODEX-6.md) | A em 32, 50 históricos | 3/4 não aditivas nos pontos | Halo −0,365 σ_ref |
| CF5 + I, [C7](RELATORIO-CODEX-7.md) | A em 64, 50 históricos | 4/4, máximo absoluto 0,165 | Interação com ΔA +1,795. O cruzado linear perde 3,18% |
| Mapas e I integral | A em 64, mesmos 50 | 2/4, linear −0,343 e degrau −0,294 | Modos baixos ausentes distorcem I |
| Regional e I integral | A em 64, mesmos 50 | 3/4, linear −0,172, não linear −0,162, halo −0,157 e degrau −0,240 | Aditiva −3,148. Na interação histórica, viés −0,211 apesar de ΔA −0,032 |
| Quadrática + I, pixels | Potência em 256, 1.280 novos | Limite simultâneo cruzado 0,193 σ_ref | Sentidos individuais 0,230 e 0,268 |
| Campo, [C8](RELATORIO-CODEX-8.md) | A, cobertura e largura | Só a não linear passou em 64 | Aditiva −0,257 e cobertura limpa de 54% |
| CF5 em GPU, C7 | NSIDE 256 | F 4/5, nulos 4/4, A 4/4 | Com I, A 4/4 em 50 céus |

A comparação de A usa o viés assinado (média de Â − 1) / σ_ref, diferente do ΔA contra o limpo bruto. Nos 50 históricos o limpo bruto já parte de −0,179. Nos 512 da nova reserva ele parte de −0,051. A frequência de aprovação de A acima é pontual. O resultado de potência da quadrática não mede A nem cobertura cosmológica.

**Decisão de desenvolvimento.** Manter CF5 + I como referência de amplitude e guardar a expansão regional como diagnóstico de resíduos. A calibração em limpos por ativação preserva o nulo, mas não identifica a resposta quando uma expansão é causada por sinal. A versão com injeções distingue melhor os modos baixos e ainda mistura pares de mapas com respostas distintas. O próximo teste deve condicionar a resposta também à forma espacial do termo selecionado, por exemplo à sua fração de potência em cada banda, e excluir famílias inteiras da calibração. Até lá, não aplicaria uma transferência universal aos dados.

<!-- GPU_INICIO -->
### CF5 em GPU, NSIDE 256

A configuração tem 1.536 campos de treino e 384 de limiar.
A comparação com a CPU em 64 inclui a mudança de resolução. O placar conta vitórias em RMS de F sobre a linear de 16 mapas, alterações menores em módulo nos nulos frente aos blocos 8 e famílias não aditivas com viés de A sob o limite pontual de 0,2.

| Família | RMS CPU / GPU (%) | Próprio − outro CPU / GPU | Viés CPU / GPU | Com I CPU / GPU |
|---|---:|---:|---:|---:|
| Limpo | 0,000 / 0,000 | +0,000 / +0,000 | -0,179 / -0,159 | -0,179 / -0,159 |
| Linear | 1,428 / 1,294 | -0,004 / +0,001 | +0,020 / -0,055 | -0,132 / -0,155 |
| Não linear | 0,921 / 0,917 | +0,009 / +0,004 | -0,065 / -0,070 | -0,159 / -0,127 |
| Halo | 0,733 / 0,726 | +0,017 / +0,014 | -0,099 / -0,068 | -0,147 / -0,097 |
| Degrau | 0,704 / 0,647 | +0,023 / +0,020 | -0,111 / -0,104 | -0,165 / -0,134 |
| Aditiva | 0,429 / 0,423 | +0,015 / +0,012 | -3,068 / -4,714 | -3,115 / -4,752 |

[amplitude](../saidas/c13/gpu256/amplitude.csv) · [nulos](../saidas/c13/gpu256/nulos.csv) · [bandas](../saidas/c13/gpu256/bandas.csv) · [limites](../saidas/c13/gpu256/limites.csv)
<!-- GPU_FIM -->

O [registro da execução](../saidas/c7/a100/c7_parcial.log) confirma 50 validações. A [configuração](../saidas/c7/a100/ns256/config.json) identifica CUDA e a mesma assinatura de código do ensaio local do pacote. O treino de H usa a A100 e o ajuste de I roda em CPU sobre as saídas de H. O teste em 256 usa σ_ref = 0,012081, contra 0,019164 em 64.

**Antes de I, CF5 em 256 repete o placar pontual de 64.** Ganha em RMS de F em quatro famílias. Perde na linear, com 1,294% contra 1,053%. Nos limpos lognormais e gaussianos, a resposta de CF5 é identidade até precisão numérica em 2–9 e 80–129. Nos lognormais, a linear de blocos remove 11,73% no auto baixo e acrescenta 0,157% no alto. A maior magnitude de viés nas quatro não aditivas é 0,104 σ_ref. Os EP individuais do viés são próximos de 0,14 σ_ref.

O contraste próprio − outro na linear ficou em +0,0007 ± 0,0103 σ_ref. O ΔA de +0,1036 nessa família se decompõe em −0,0269 do oráculo, +0,1298 de outro − oráculo e +0,0007 de próprio − outro. No halo e no degrau ainda há +0,0141 ± 0,0049 e +0,0197 ± 0,0064 de dependência do próprio céu. Na aditiva, o oráculo sozinho já desloca A em −4,577 σ_ref. O menor RMS de F não recupera a diluição.

### Efeito de I na entrega completa

Conferi os [coeficientes](../saidas/c7/a100/ns256/I/coef.npz) e o [log final](../saidas/c7/a100/c7.log). I usou 1.280 pares para estimar a resposta e separou 256 para validação, com ΔA de +0,0118 σ_ref na reserva do prior. As tabelas externas contêm 300 amplitudes e 3.600 medições espectrais (50 céus, seis famílias, seis bandas e dois espectros). As amplitudes antes de I reproduzem o resumo de H. Na tabela, a seta é a mudança de ΔA em σ_ref de 256. Os espectros são razões após I em 2–9. EP de teste com transferência fixa.

| Família | ΔA em 256 | Auto 256 | Cruzado 256 | Cruzado 64 |
|---|---:|---:|---:|---:|
| Linear | +0,104 → +0,004 ± 0,019 | 0,9811 ± 0,0176 | 0,9737 ± 0,0110 | 0,9682 |
| Não linear | +0,088 → +0,031 ± 0,022 | 0,9716 ± 0,0087 | 0,9861 ± 0,0057 | 0,9870 |
| Halo | +0,090 → +0,061 ± 0,021 | 0,9971 ± 0,0099 | 1,0039 ± 0,0063 | 1,0047 |
| Degrau | +0,055 → +0,024 ± 0,015 | 1,0029 ± 0,0112 | 1,0056 ± 0,0081 | 1,0005 |
| Aditiva | −4,556 → −4,593 ± 0,023 | 0,9060 ± 0,0084 | 0,9729 ± 0,0055 | 0,9738 |

**A melhora de ΔA coexiste com aumento do viés absoluto.** Em 256 o limpo parte de −0,159 σ_ref. Após I, a linear acompanha esse ponto em −0,155 e o maior módulo de viés nas quatro não aditivas sobe de 0,104 para 0,155. Já o máximo de |ΔA| cai de 0,104 para 0,061, contra 0,199 → 0,047 em 64. Na linear a diferença de deslocamentos em A bruto entre 256 e 64, pareada por semente, é −0,00085 ± 0,00029 após I. Nas demais não aditivas o módulo dessa diferença é inferior a 0,00013.

Reamostrei os mesmos 50 identificadores conjuntamente nas quatro famílias 10.000 vezes, mantendo σ_ref e I fixos e usando o máximo dos desvios centrados. Os limites de 95% para |ΔA| máximo em 256 foram 0,153 antes e 0,111 depois. Para o viés absoluto foram 0,399 e 0,450. Em 64 após I esses dois limites são 0,087 e 0,450, respectivamente. A precisão pareada sustenta a preservação relativa de A nestas famílias. A calibração absoluta e a recuperação de cada banda continuam em aberto. Na linear o cruzado ainda perde 2,63 ± 1,10% em 256. Na não linear o auto perde 2,84 ± 0,87%.

## 6. Reprodução

Ambiente do projeto, dois fios numéricos por execução, caches em `saidas/c13/`. O fluxo em 64 lê a geometria e os bancos de C5, C7 e os controles de C10. Os arquivos intermediários mantêm uma assinatura do procedimento. Reexecutar com os mesmos insumos reutiliza os blocos já medidos.

```bash
.venv/bin/python -B scripts/c13_banco.py
.venv/bin/python -B scripts/c13_selecao.py
.venv/bin/python -B scripts/c13_congelar.py
.venv/bin/python -B scripts/c13_calibrar.py
.venv/bin/python -B scripts/c13_contrastes.py
.venv/bin/python -B scripts/c13_suporte.py
.venv/bin/python -B scripts/c13_testes.py
```

O lote externo usa `scripts/c13_pacote.py` e o comando padrão de `scripts/c13_colab.py` em CPU. A análise local abaixo pressupõe a pasta entregue. As três primeiras sementes do piloto usadas para regressão são geradas em separado.

```bash
.venv/bin/python -B scripts/c13_lote.py
.venv/bin/python -B scripts/c13_colab.py --inicio 50 --ceus 3 --procs 1
.venv/bin/python -B scripts/c13_transporte.py
.venv/bin/python -B scripts/c13_auditar.py
.venv/bin/python -B scripts/c13_poder.py
.venv/bin/python -B scripts/c13_figura.py
.venv/bin/python -B scripts/c13_a100.py --atualizar
```

[Seis testes aprovados](../saidas/c13/testes.log) · [Implementação do detector](../src/transferencia/selecao.py) · [Geração e seleção](../scripts/c13_selecao.py) · [Calibração e erros](../scripts/c13_calibrar.py) · [Auditoria da entrega](../scripts/c13_auditar.py) · [Planejamento](../scripts/c13_poder.py)

## 7. Controle exploratório de concordância entre partes

Depois de analisar a reserva principal, registrei um teste suplementar. Um falso positivo em uma parte e uma direção forte em todas as partes podem ter respostas diferentes mesmo com o mesmo RMS global. Mantenho os pesos regionais e os 1.536 campos de calibração fixos. Para I, separo os casos sem expansão, os disparos parciais ou discordantes e a escolha unânime do mesmo grupo nas cinco partes. Nos dois últimos casos separo também mapas e harmônicos. Vou testar em 256 novos campos de 46.000 a 46.255, com nulos e produtos poeira × seeing em 1%, 3% e 5%, compartilhando a função dentro de cada campo. A calibração continua sem os três pares específicos. Nenhum desses novos campos altera a avaliação principal.

**Separar expansões unânimes ajuda o cruzado, mas o sinal fraco quase sempre passa sem acionar o detector.** Reajustei os momentos na base regional usando os regressores antigos se não houve disparo. Nas outras situações usei intercepto e amplitude estimada por classe de concordância e de grupo. A tabela compara os mesmos pesos sob as duas calibrações em ℓ 2–9. As quatro linhas compartilham 256 campos independentes do treino e da reserva de 512.

| RMS injetado | Alguma expansão | Mesmo grupo nas cinco | RMS de erro em F | Auto integral → concordância | Cruzado integral → concordância | Limite conjunto, sem I / integral / concordância |
|---|---:|---:|---:|---:|---:|---:|
| Limpo | 18 | 0 | 0,073% | 0,9905 → 0,9913 | 0,9988 → 1,0000 | 0,86 / 1,49 / 1,38% |
| 1% | 42 | 1 | 1,041% | 1,0593 → 1,0609 | 0,9972 → 0,9995 | 8,40 / 7,50 / 7,66% |
| 3% | 256 | 254 | 0,781% | 0,9966 → 0,9851 | 1,0256 → 1,0103 | 1,64 / 3,41 / 3,04% |
| 5% | 256 | 256 | 0,951% | 0,9913 → 0,9826 | 1,0264 → 1,0188 | 1,90 / 3,35 / 3,06% |

A 1%, 210 céus ficaram sem ativação de CF5 e sem expansão. Sua soma de diferenças para o limpo dividida pela soma limpa de todos os 256 explica +6,82 pontos percentuais dos +6,97% no auto sem I. Nesses céus os regressores condicionais são todos zero. A correção é identidade por construção. Isso localiza uma segunda falha, anterior à regressão da transferência. Em 5% o cruzado melhora, mas o auto cai para 0,9826 ± 0,0059. Não promoveria a variante por concordância.

[Resultados do controle](../saidas/c13/concordancia.csv) · [Banco adicional](../scripts/c13_extra_banco.py) · [Experimento](../scripts/c13_concordancia.py). Para reproduzir, executar os dois scripts nessa ordem após a sequência principal, com o mesmo Python.
