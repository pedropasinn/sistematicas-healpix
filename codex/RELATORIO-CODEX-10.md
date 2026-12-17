# Rodada 10 · transferência de potência e seleção de termos por resíduos

**Em ℓ 2–9, só a quadrática + I passa pelos valores centrais nas três famílias. Nenhum método por pesos demonstrou passar a 95%.** Com 80 céus de calibração e 80 de teste, o melhor limite simultâneo foi 0,298 σ_ref, acima do orçamento de 0,2. Os dois boostings ainda têm amostras parciais.

**O detector encontrou o par correto em todas as 50 interações de 5%.** O erro de F caiu de 4,62% para 0,99%. A calibração de CF5 aplicada aos novos pesos elevou o excesso de potência em 2–9 de 1,0% para 7,0%. Na direção ortogonal, só houve recuperação ao incluir explicitamente funções espaciais. Recomendo manter CF5 + I congelado como controle e calibrar de novo o procedimento completo de seleção antes de aplicá-lo a dados.

[Figura da transferência](../saidas/c10/transferencia.png) · [Resultados dos pesos](#3-resposta-dos-pesos-no-lote-atualizado) · [Detector](#4-desempenho-do-detector) · [Placar](#5-placar-atualizado)

## Protocolo antes do teste

Li a passagem 10, a rodada 7, os geradores e os resumos públicos do lote. As razões sobre o lote todo já eram conhecidas. A separação abaixo impede que um céu de teste entre na calibração. Não equivale a cegamento retrospectivo.

- Uso o lote nativo NSIDE 256. O rótulo 2–10 significa 2 ≤ ℓ < 10. Todos os 12 intervalos são semiabertos. Divido as sementes 50–209 em pares consecutivos e sorteio uma de cada para calibrar, com semente 100010. A outra fica para teste, preservando a divisão entre famílias, métodos e geometrias. Uso todos os JSON válidos disponíveis para cada combinação. Boosting parcial é exploratório.
- Estimador principal I diagonal, razão das médias corrigida/limpa em cada intervalo, calibrado exclusivamente nos nulos. Aplico o mesmo operador às três famílias e aos dados. Mostro também a transferência ao calibrar em cada família e a matriz afim da regressão dos espectros pareados, regularizada em direção à diagonal. Reportarei separadamente a resposta física local às potências gaussianas por escore se puder reproduzir as realizações. Não confundirei regressão de pseudoespectros ruidosos com injeção de modos.
- Para a banda baixa, Δ é a média da diferença pareada para o limpo bruto em unidades da dispersão de um céu limpo na calibração completa. Adapto a [régua de aceitação do projeto](../notas/ENVIO-CHATGPT-COMPLETO.md) ao observável disponível. Exijo limite superior simultâneo de 95% de |Δ| < 0,2 nas três famílias, com reamostragem de céus inteiros nas duas metades. Mostro também o veredito pontual, dispersão e erro quadrático frente ao limpo. Para preferir um método mais complexo, examino ganho de 10% no erro quadrático frente à linear na mesma geometria. Os JSON não medem cobertura cosmológica nem f_NL.
- Em 64, repito CF5 + I. A busca de resíduos, a escolha dos termos e seus coeficientes ficarão inteiramente no complemento da parte a corrigir. Calibro o máximo dos testes por mapa, por par e por dobra em nulos separados. O custo será medido em nulos independentes e nos 50 pares originais, com a interação de 5% e a mesma direção ortogonal de C5. Uma calibração antiga só é testada como transporte quando o estimador muda.

## 1. Construção e auditoria da resposta

Os JSON de `lote` e `colab_0` contêm repetições das mesmas sementes. Preferi `lote`, conferindo a igualdade das bandas. Linear e quadrática já chegaram em 160 céus por família e partição. **Ambos** os boostings ainda estavam parciais na abertura. O CSV agregado não contém os pares individuais. Uso os JSON e registro arquivo, semente, divisão e hash das três séries em cada linha do manifesto. A divisão 80/80 fixa também o lado de cada chegada tardia. Famílias incompletas podem conter subconjuntos diferentes, com pesos de bootstrap comuns quando coincidem.

Reproduzi os 160 espectros limpos a partir das sementes, gerador e máscara de C1, com tolerância relativa 10⁻⁶ e absoluta 10⁻¹². Mantive o pseudoespectro da janela real, subtração de Poisson, ℓ máximo de cálculo 300 e as 12 bandas gravadas. Nenhum ℓ individual dentro de uma banda é identificável nos JSON. Os resumos salvos dos dados reais continham só parte dos métodos. Recalculei diretamente com cada F salvo e validei o espectro bruto contra os dois resumos.

Há três objetos diferentes, todos com incerteza de calibração.

1. **R diagonal** é ⟨Y⟩/⟨X⟩ com Y mitigado e X limpo. Corrijo por divisão antes de agregar ℓ 2–9. Registro também oráculo/limpo. A família calibradora principal é limpa, inclusive para os dados. Calibrar na mesma família contaminada pressupõe conhecer o contaminante.
2. **Matriz afim empírica** em Y = a + R X + ε. Centro pelas médias e divido as duas séries pelo desvio do limpo de cada banda. Ajusto a diferença frente à matriz diagonal com ridge 0,5 somado à matriz de covariância padronizada. Desfaço as escalas e inverto em coordenadas padronizadas com piso singular 0,10. As colunas de entrada incluem ruído correlacionado com a saída. É um preditor local que pode estimar mistura aparente mesmo sem acoplamento físico.
3. **Resposta local por escore**. Para cada banda de entrada j perturbo a log-variância das componentes gaussianas independentes que alimentam o gerador, mantendo a transformação exponencial e seu deslocamento fiducial fixos. A derivada da log-densidade é sⱼ = Σ(z²−1)/2, com uma normal para m = 0 e duas para m > 0. Ao derivar a média sob a integral, ∂⟨Yᵢ⟩/∂ln Pⱼ = Cov(Yᵢ,sⱼ). Divido por ⟨Xᵢ⟩. Também calculo a resposta do limpo e a diferença pareada. Inclui máscara, mistura lognormal, Poisson e ajuste sem precisar derivar as árvores. É uma intervenção no espectro gaussiano inicial, diferente de variar a cosmologia inteira. A variância de Monte Carlo nas colunas de muitos modos é alta. Não inverto essa matriz para uso nos dados.

Os intervalos percentis por elemento e os erros padrão usam 3.000 reamostragens multinomiais das duas metades, refazendo os ajustes. Para o limite simultâneo somo a |Δ| o percentil 95 do máximo dos desvios absolutos de bootstrap centrados nas três famílias de um método e geometria. Excluo sorteios degenerados com menos de três céus distintos em qualquer subconjunto. O EP dos espectros reais só reflete incerteza de calibração. As dobras salvas foram sorteadas com inteiros independentes por pixel ou pai, ao passo que o lote usa permutação equilibrada ou equilíbrio de área e mapas. Mantive a semente 42 nos reajustes reais com a regra do lote.

### Primeiro resultado na reserva

No primeiro corte obtive 2.063 chaves únicas e 85 repetições, sem divergência de espectro entre duplicatas. A dispersão limpa de referência em 2–9 foi 1,15514 × 10⁻⁵. A quadrática diagonal teve máximo pontual de 0,083 σ_ref com pixels e 0,098 com blocos, mas limites simultâneos de 0,298 e 0,334. A linear deixou mais de 1 σ_ref na não linear. Nenhum método demonstrou cumprir o critério de 95%. O controle adicional de boosting real em pixels foi interrompido. Passei a salvá-lo por dobra.

## 2. Desenho do detector antes do novo teste

Reutilizo CF5 congelado. No complemento de cada parte, retiro de cada candidato a projeção sobre o monopolo e as direções observáveis da base Q. Os escores dessas colunas contra o resíduo após o ajuste são, por ortogonalidade, os mesmos contra a densidade normalizada antes de subtrair a previsão linear. A busca não vê a parte de aplicação. Uso dois limiares suaves por mapa, seus produtos nos 120 pares dos 16 mapas e uma estatística quadrática por grupo com covariância de nulos. Calibro o máximo sobre grupos e dobras a 5% por céu. Adiciono no máximo o grupo mais significativo por dobra e volto a estimar o contexto descontando sua contribuição.

A prova principal só usa os mapas. Como controle de suporte, testarei também um dicionário espacial explícito de senos e cossenos de ascensão reta de frequências inteiras 1 a 32. Ele inclui de propósito a frequência 23 do adversário já conhecido. Uma vitória desse controle não seria descoberta cega. Não incluo δ nem F verdadeiro em nenhuma escolha. Uso 1.536 nulos de treino da rodada 5 para as covariâncias, 1.280 campos da calibração 7 para o corte do máximo e os últimos 256 campos separados para testar falsos positivos, além dos 50 originais. Reaplico I congelado como controle de transporte. Reporto também a mudança no próprio mapa.

## 3. Resposta dos pesos no lote atualizado

**Nenhum dos seis ajustes cumpre a exigência de 95% em ℓ 2–9.** A quadrática passa nas duas geometrias pelos valores centrais com I diagonal. É o único método que o faz neste corte. Usei os JSON mais recentes, inclusive chegadas posteriores à tabela agregada. São 2.103 combinações únicas, com 85 repetições concordantes descartadas. No boosting de pixels há 42 limpos, 43 não lineares e 43 halos. No de blocos há 19, 18 e 18, respectivamente. Resultados de boosting são provisórios e as primeiras sementes disponíveis podem não representar as demais.

### Calibração no limpo e aplicação sem retreino

A primeira coluna numérica é o número de nulos usado para medir R. O número de testes é dado na ordem das famílias. Diferenças em σ_ref, ± um EP das duas metades. A última coluna é o limite simultâneo do maior módulo nas três famílias.

| Pesos | Cal. | Teste | Limpo | Não linear | Halo | Limite 95% |
|---|---:|---:|---:|---:|---:|---:|
| Linear, pixels | 80 | 80 / 80 / 80 | −0,016 ± 0,083 | +1,105 ± 0,161 | +0,023 ± 0,087 | 1,425 |
| Linear, blocos | 80 | 80 / 80 / 80 | −0,042 ± 0,085 | +1,071 ± 0,161 | −0,011 ± 0,088 | 1,391 |
| Quadrática, pixels | 80 | 80 / 80 / 80 | −0,079 ± 0,098 | +0,083 ± 0,110 | −0,070 ± 0,097 | **0,298** |
| Quadrática, blocos | 80 | 80 / 80 / 80 | −0,098 ± 0,106 | +0,068 ± 0,117 | −0,093 ± 0,106 | 0,334 |
| Boosting, pixels | 22 | 20 / 24 / 23 | +0,048 ± 0,546 | −0,610 ± 0,437 | +0,047 ± 0,565 | 1,855 |
| Boosting, blocos | 10 | 9 / 9 / 9 | +0,182 ± 0,283 | −0,446 ± 0,378 | +0,405 ± 0,374 | 1,251 |

Os testes do halo e do limpo são próximos para a linear. Na não linear, I aumenta uma potência já excessiva. Inverter o sentido do transporte confirma o problema. Calibrando na não linear e aplicando ao limpo, a linear dá −1,004 ± 0,118 em pixels e −1,014 ± 0,116 em blocos. Para a quadrática os mesmos números são −0,240 ± 0,095 e −0,264 ± 0,102. O sucesso pontual da quadrática depende da família usada para calibrar. A média do erro quadrático pareado da quadrática, relativa à linear, cai para 0,249 em pixels e 0,283 em blocos na não linear. Em contrapartida sobe para 1,472 e 1,693 no limpo e 1,282 e 1,488 no halo. Não há ganho de 10% uniforme.

A matriz afim tampouco passa. Máximos pontuais nas três famílias de 1,181 / 1,139 para linear, 0,130 / 0,125 para quadrática e 0,443 / 0,494 para boosting, em pixels / blocos. Os limites de 95% da quadrática sobem para 0,374 e 0,387. Com boosting de pixels o menor valor singular padronizado foi 0,094 e a inversa precisou do piso em 71,6% das reamostragens. Não recomendaria essa inversão. As amostras de boosting não sustentam uma matriz livre de 12 bandas.

### Forma da transferência

| Método | R em 2–3 | R em 8–9 | R em 80–129 |
|---|---:|---:|---:|
| Linear, pixels | 0,641 ± 0,029 | 0,959 ± 0,007 | 0,9997 ± 0,0001 |
| Linear, blocos | 0,683 ± 0,031 | 1,001 ± 0,008 | 1,0014 ± 0,0001 |
| Quadrática, pixels | 0,551 ± 0,027 | 0,934 ± 0,009 | 0,9991 ± 0,0001 |
| Quadrática, blocos | 0,607 ± 0,029 | 0,998 ± 0,012 | 1,0033 ± 0,0005 |
| Boosting, pixels | 0,084 ± 0,017 | 0,298 ± 0,013 | 0,9181 ± 0,0008 |
| Boosting, blocos | 0,748 ± 0,031 | 0,922 ± 0,029 | 1,0006 ± 0,0002 |

Na primeira banda a quadrática de pixels tem inclinação afim diagonal de 0,481 ± 0,039. A resposta por escore à potência inicial dessa banda é 0,222 ± 0,089 para a saída e 0,527 ± 0,135 para o limpo. A diferença pareada é −0,306 ± 0,101. O escore mede a perda de sensibilidade e tem grande erro. Dividir pelo R médio de 0,551 não garante a derivada correta. O fato de o próprio limpo responder abaixo de um é compatível com mistura de modos e ruído na janela. As unidades de resposta não são intercambiáveis.

### Aplicação aos dados LRG Main 1

Médias em 2–9 em unidades de 10⁻⁵. O bruto sem pesos dá 26,631. O primeiro conjunto usa diretamente os arquivos F solicitados. A coluna final muda apenas o sorteio de dobras para seguir a regra do lote, com calibração diagonal. Cada ± mede apenas o erro na transferência com os dados fixos.

| Pesos | Antes de I | Diagonal | Matriz afim | Diagonal com dobras do lote |
|---|---:|---:|---:|---:|
| Linear, pixels | 16,114 | 20,370 ± 0,444 | 22,684 ± 1,185 | 20,392 |
| Linear, blocos | 16,897 | 20,231 ± 0,443 | 22,629 ± 1,218 | 19,623 |
| Quadrática, pixels | 12,078 | 16,102 ± 0,307 | 18,379 ± 0,832 | 16,139 |
| Quadrática, blocos | 13,525 | 16,639 ± 0,327 | 18,580 ± 0,909 | 15,416 |
| Boosting, pixels | 2,765 | 15,203 ± 1,314 | 13,645 ± 3,146 | — |
| Boosting, blocos | 10,922 | 13,305 ± 0,436 | 13,665 ± 0,815 | 12,017 |

A diferença entre a quadrática e a linear após I supera as barras de calibração. A verdade do céu real é desconhecida. A geometria importa até entre duas implementações de blocos 8. O reajuste extra do boosting de pixels terminou com sinal 15 em tentativas repetidas, inclusive ao separar as dobras. Não obtive esse controle. As correções dos seis conjuntos F originais estão completas. Não extrapolei I a GAM e rede, que têm arquivos reais mas não têm calibração correspondente no lote.

[Manifesto](../saidas/c10/manifesto.csv) · [Curvas e interceptos](../saidas/c10/curvas.csv) · [Matrizes e incertezas](../saidas/c10/matriz.csv) · [Resultados por céu](../saidas/c10/teste_ceus.csv) · [Reserva por banda](../saidas/c10/teste_bandas.csv) · [Trocas de família](../saidas/c10/transporte.csv) · [Placar dos pesos](../saidas/c10/placar_pesos.csv) · [Espectros reais](../saidas/c10/reais.csv). Em reais.csv, ell = 0 identifica a média 2–9, não o monopolo. Demais valores de ell são os limites inferiores das bandas.

## 4. Desempenho do detector

**O detector resolveu a interação de 5% nos mapas, mas a calibração espectral de CF5 perdeu validade.** Os dois dicionários identificaram EBV × PSFSIZE da banda injetada em todas as 250 decisões, 45 em g, 110 em r e 95 em z. São 50 funções com cinco dobras correlacionadas por função. As inclinações e os centros injetados variam. A família de produtos tanh já era conhecida e orientou o dicionário. É uma prova de recuperação dentro dessa classe, em uma única geometria.

### Regra aplicada

- Em NSIDE 64, preservei as cinco partes de pais NSIDE 8 de CF5. Em cada mapa padronizado x, usei tanh[2(x ± 0,45)] centradas por área. Cada par gera quatro produtos. Padronizei as colunas e removi monopolo e as 54 ou 55 direções observáveis de Q só no treino. O resíduo corresponde ao ajuste linear antes do piso. O escore de cada coluna residualizada é a soma ponderada pelas contagens dividida pelas contagens totais do treino.
- Centrei os escores e estimei a covariância nos 1.536 nulos de treino. Usei a pseudoinversa com corte relativo 10⁻⁷. Para comparar grupos usei −2 log p nominal de χ² com 2 ou 4 graus de liberdade. A decisão usa a distribuição empírica do máximo por céu. Nos campos 30.000–31.279 com novas contagens limpas, 63/1.280 superaram o corte em cada variante. Os cortes foram 17,7546 para os 136 grupos e 18,1525 com os 32 grupos espaciais extras.
- Se a dobra ultrapassa o corte, ajusto apenas o grupo vencedor com penalidade 0,002 na diagonal do Gram residualizado. Desconto sua previsão do contexto, reestimo CF5 e somo a contribuição do grupo na parte excluída. Aplico o piso 0,1 e uma única normalização global por área. Mantive o I da [rodada 7](RELATORIO-CODEX-7.md) calculado com o contexto original, antes de expandir. Isso isola o efeito da mudança de pesos sob a mesma correção.

### Amplitude e custo em limpos

A é a amplitude fatorial de C7 com densidade conhecida. ΔA é a diferença para o limpo bruto pareado dividida por σ_ref = 0,019164 dos 50 limpos originais. A última coluna mede (média de Â após I − 1) / σ_ref. O limpo original já parte de −0,179 σ_ref. As barras são erros padrão entre céus, mantendo I, o detector e σ_ref fixos. RMS é a média entre céus do erro quadrático médio **em raiz** de F estimado / F verdadeiro − 1, ponderado por área. Disparo conta céus com pelo menos uma expansão.

| Teste | Ajuste | Disparos | RMS de F | ΔA antes de I | ΔA depois de I | Viés de A |
|---|---|---:|---:|---:|---:|---:|
| Reserva limpa | CF5 | — | 0,003% | +0,0003 | +0,0003 ± 0,0003 | −0,008 |
| Reserva limpa | Mapas | 16/256 | 0,056% | +0,0056 | +0,0056 ± 0,0017 | −0,003 |
| Reserva limpa | Mapas e espaço | 16/256 | 0,054% | +0,0059 | +0,0058 ± 0,0018 | −0,002 |
| Limpo original | CF5 | — | 0,000% | 0 | 0 | −0,179 |
| Limpo original | Mapas | 2/50 | 0,029% | +0,0029 | +0,0029 ± 0,0023 | −0,176 |
| Interação 5% | CF5 | — | 4,620% | +1,917 | +1,795 ± 0,050 | +1,615 |
| Interação 5% | Ambos os dicionários | 50/50 | 0,989% | +0,109 | −0,013 ± 0,018 | −0,193 |
| Ortogonal | CF5 | — | 5,033% | +2,518 | +2,518 ± 0,054 | +2,339 |
| Ortogonal | Mapas | 5/50 | 5,041% | +2,528 | +2,528 ± 0,055 | +2,349 |
| Ortogonal | Mapas e espaço | 50/50 | 0,981% | +0,077 | +0,077 ± 0,018 | −0,102 |

A reserva usa os campos 31.280–31.535, separados dos ajustes de I e do limiar, com Poisson limpo novo. Os 16 falsos positivos do detector de mapas correspondem a 6,25% dos céus (intervalo de Wilson de 95% de 3,9% a 9,9%) e 18/1.280 dobras. O custo médio é pequeno, mas mensurável. Nas quatro famílias não aditivas de C7 o viés com expansão por mapas ficou entre −0,162 e −0,131 σ_ref. Na aditiva permaneceu em −3,113. A diluição por intrusos continua fora do modelo.

**Limite da busca.** A ondulação ortogonal só acionou os mapas em 7/250 dobras. O erro e a amplitude praticamente não mudaram. Ao oferecer os senos e cossenos, a frequência 23 venceu nas 250 dobras. Esse controle inclui a direção conhecida do adversário e demonstra a importância da escolha dos candidatos. Um resíduo grande pode ter projeção quase nula em todos os grupos testados.

### Potência e dependência do próprio céu

Razões das médias em relação aos mesmos céus limpos brutos. O cruzado usa o campo verdadeiro em ambos os espectros. Cada seta mostra o efeito de transportar I de CF5. A incerteza se refere ao valor à direita.

| Teste e ajuste | Auto 2–9 | Cruzado 2–9 | Auto 80–129 após I |
|---|---:|---:|---:|
| Reserva, mapas | 0,9969 → 0,9969 ± 0,0014 | 0,9972 → 0,9972 ± 0,0013 | 1,00008 ± 0,00003 |
| Interação, CF5 | 1,9125 → 2,0237 ± 0,0726 | 0,8726 → 0,9351 ± 0,0248 | 1,01962 ± 0,00099 |
| Interação, mapas | 1,0103 → 1,0699 ± 0,0092 | 0,9907 → 1,0613 ± 0,0060 | 0,99980 ± 0,00056 |
| Ortogonal, mapas | 1,0121 → 1,0121 ± 0,0058 | 0,9978 → 0,9978 ± 0,0029 | 1,00656 ± 0,00056 |
| Ortogonal, mapas e espaço | 1,0023 → 1,0023 ± 0,0055 | 0,9960 → 0,9960 ± 0,0029 | 1,00118 ± 0,00047 |

Na interação, a correção de A quase cancela o deslocamento pareado. No auto e no cruzado em 2–9, o mesmo procedimento piora o resultado. Na reserva, CF5 + I sozinho dá auto de 0,99975 ± 0,00025 em 2–9. A expansão reduz esse valor em cerca de 0,28 ponto percentual. Para recalibrar, é preciso repetir a seleção em simulações independentes e incluir a ativação e a amplitude dos grupos novos entre os condicionantes. Os 50 pares ficam fora desse ajuste.

**Próprio − outro com F fixo.** Trocar diretamente pesos entre as 50 interações misturaria dependência em δ e mudança de função. Para cada função gerei mais quatro céus a partir de 200 campos da reserva, com desbaste e superposição de Poisson. Comparei a média das cinco amplitudes na diagonal à dos vinte pares fora dela, em unidades de σ_ref. Calculei o EP entre os 50 grupos. A correção aditiva de A associada a cada conjunto de pesos cancela no contraste. O diagnóstico inclui sinal e ruído e reutiliza a reserva, portanto não é uma segunda validação independente.

| Família | CF5 | Mapas | Mapas e espaço |
|---|---:|---:|---:|
| Limpo | 0 | +0,00036 ± 0,00059 | +0,00073 ± 0,00062 |
| Interação | +0,00095 ± 0,00806 | −0,00909 ± 0,00430 | −0,00909 ± 0,00430 |
| Ortogonal | 0 | −0,00000 ± 0,00117 | −0,01358 ± 0,00329 |

A separação espacial evita que o detector ajuste as contagens da própria parte. Ainda sobra uma pequena dependência do céu quando a expansão é ativa, mais clara no controle espacial. Esse contraste de A tampouco garante a preservação de cada banda.

[Resumo](../saidas/c10/detector.csv) · [Por céu](../saidas/c10/detector_ceus.csv) · [Grupos escolhidos](../saidas/c10/selecoes.csv) · [Trocas](../saidas/c10/troca.csv) · [Execução do detector](../saidas/c10/detector.log) · [Execução das trocas](../saidas/c10/troca.log)

## 5. Placar atualizado

Os testes têm alvos, resoluções e referências diferentes. Uso a régua de cada rodada. Uma aprovação pontual em amplitude não certifica o espectro de baixa frequência. O lote por pesos não fornece intervalos cosmológicos para medir cobertura.

| Método e fonte | Alvo e amostra | Resultado | Limite observado |
|---|---|---|---|
| Projeção 18, [C2](RELATORIO-CODEX-2.md) e [C6](RELATORIO-CODEX-6.md) | A por verossimilhança gaussiana com monopolo e 18 coeficientes marginalizados, NSIDE 32, 50 céus por família | 3/4 não aditivas abaixo de 0,2 σ_ref em módulo, com σ_ref = 0,02589. No real completo, Â = 0,99676 [0,97550, 1,01855] | Halo −0,365 σ_ref. Seeing por células ainda desloca Â em +0,00643 ± 0,00050 frente ao limpo. Cobertura aditiva de 6% |
| CF5 + I, [C7](RELATORIO-CODEX-7.md) | A fatorial, NSIDE 64, 50 céus por família | 4/4 não aditivas pelos pontos. Máximo absoluto 0,165 σ_ref e maior Δ pareado 0,047 | Aditiva −3,115 σ_ref. Interação de 5% com Δ de +1,795. Perda no cruzado em grandes escalas |
| Quadrática + I, esta rodada | Pseudoespectro 2–9, NSIDE 256, 80 para calibrar e 80 para testar | 3/3 pelos pontos nas duas geometrias. Máximo de 0,083 em pixels e 0,098 em blocos | Nenhuma certificação a 95%. Limites de 0,298 e 0,334. Linear falha na não linear e os boostings estão incompletos |
| CF5 expandido com I antigo, esta rodada | A fatorial e espectros, NSIDE 64, 50 pares e 256 nulos | Na interação, Δ de −0,013 e viés de −0,193 σ_ref. Nos nulos, 16/256 expansões | Auto em 2–9 ainda 6,99% alto na interação. O dicionário só de mapas perde a ortogonal |
| Campo, [C4](RELATORIO-CODEX-4.md) e [C8](RELATORIO-CODEX-8.md) | A por HMC com pureza livre e 10 mil rótulos simulados, 50 céus em 64 e 32 em 128 | Em 64 só a não linear passa conjuntamente em viés, cobertura e largura (−0,174 σ_ref, 58%, 1,005). Na aditiva a largura relativa cai de 1,218 em C4 para 1,056 em C8 | Aditiva ainda em −0,257 σ_ref, apesar de ΔÂ de apenas −0,00059 ± 0,00053. Cobertura limpa de 54%. Nenhuma das três famílias passa em 128 |

**Decisão.** Para o teste de amplitude, manteria a projeção 18 como referência observacional e CF5 + I como candidato simulado. Para o espectro, levaria a quadrática diagonal de pixels a uma reserva maior, com a implementação de dobras fixada entre simulações e dados. O halo e o limpo continuam favorecendo a linear em erro quadrático. Para a base adaptativa, o próximo teste decisivo é calibrar a seleção inteira e medir simultaneamente auto e cruzado em funções novas. A aditiva exige testar pureza separadamente. O pacote C7 do Colab ficou intacto.

## 6. Reprodução e verificações

Executar na raiz com o ambiente do projeto, os JSON de C1, os F reais e os bancos locais de C5 e C7. Os scripts gravam em `saidas/c10/`. A execução de controle `scripts/c10_reais.py` é opcional e pode ser feita antes de `c10_lote.py` para incluir os reajustes adicionais da última coluna. Os seis F originais são lidos automaticamente.

```bash
.venv/bin/python -B scripts/c10_escores.py
.venv/bin/python -B scripts/c10_lote.py
.venv/bin/python -B scripts/c10_detector.py
.venv/bin/python -B scripts/c10_troca.py
.venv/bin/python -B scripts/c10_figura.py
.venv/bin/python -B scripts/c10_testes.py
```

O [manifesto](../saidas/c10/manifesto.csv) identifica o corte de 2.103 chaves. Reexecutar o lote inclui novas chegadas e atualiza as tabelas. As sementes de cada metade permanecem fixas. A média 2–9 usa pesos iguais nas quatro bandas [2,4), [4,6), [6,8), [8,10). Os [seis testes](../saidas/c10/testes.log) passaram. Conferi a recuperação de uma resposta diagonal conhecida, a separação de amostras, os momentos dos escores, a invariância à alteração das contagens excluídas, a identificação das direções injetadas e a reprodução de CF5 em 400 casos comuns com C7. A troca também reproduziu as 450 amplitudes próprias originais antes de calcular as diferenças.

[Código da resposta](../src/transferencia/resposta.py) · [Leitura e escores](../src/transferencia/lote.py) · [Detector](../src/transferencia/detector.py) · [Lote](../scripts/c10_lote.py) · [Experimento de seleção](../scripts/c10_detector.py) · [Troca com F fixo](../scripts/c10_troca.py)
