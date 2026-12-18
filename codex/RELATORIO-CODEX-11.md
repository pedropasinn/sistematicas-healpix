# Rodada 11 · O campo na resolução nativa

**O desvio de 256 vem principalmente da precisão local quando as contagens são ruidosas.** O teste de escore reproduz a direção e a ordem de grandeza sem amostrador. Com o espectro harmônico do gerador, a A100 elevou a média de 0,96426 para 0,99343 na limpa, de 0,96571 para 0,99586 na não linear e de 0,96422 para 0,99675 na aditiva. São quatro céus, com limitações de convergência nos coeficientes de seleção.

**A calibração simulada atende aos limites de largura e de R̂ da aditiva em 64 e 128, mas falha no critério de viés.** Na A100, os 82 casos aditivos calibrados dessas duas resoluções passam em R̂ de A e p. Só a não linear em 64 passa nos três limites com o prior calibrado. Com prior misto, o novo transporte conjunto e 4.000 passos retidos também passam em 82/82. O ESS por segundo de A quase triplica. O ganho de convergência não corrige o viés nem reduz a largura do prior misto.

**No bin 1, o excesso de pares a menos de 4′ explica a maior parte da mudança de variância com a resolução.** A contribuição de intrusos permitida pelos espectros é insuficiente para explicar o excesso nativo mesmo sob uma distribuição espacial adversarial.

![Inicialização, viés da precisão local e dependência de escala no bin real](../saidas/c11/diagnostico.png)

As barras do painel B são erros padrão entre os 12 blocos. No painel C mostram a dispersão de um céu entre os 50 mocks limpos.

[Comparação em CUDA](../saidas/c11/A100.md) · [Diagnósticos das cadeias](../saidas/c11/a100_resumo.csv) · [Contrastes pareados](../saidas/c11/a100_pareado.csv)

## 1. Diagnóstico de NSIDE 256

**Resultado principal da A100 em 256.** Recalculei os diagnósticos dos 12 NPZ e conferi o identificador SHA-256 da entrada, os percentis e os resultados contra o CSV recebido. Prior misto nas duas colunas, quatro cadeias, 400 + 2.000. As doze diferenças por família e ID são positivas. Os intervalos pareados são descritivos com apenas quatro céus.

| Família | C8 local de dez vizinhos | C11 harmônico | ΔA [bootstrap 95%] | Cobertura C11 | Meia largura | R̂ A e p < 1,01 |
|---|---:|---:|---:|---:|---:|---:|
|Limpa|0,96426|0,99343|+0,02918 [0,02736, 0,03083]|2/4|0,00990|4/4|
|Não linear|0,96571|0,99586|+0,03015 [0,02696, 0,03288]|3/4|0,01182|4/4|
|Aditiva|0,96422|0,99675|+0,03252 [0,02845, 0,03556]|4/4|0,01578|3/4|

A mudança recuperou cerca de 82% do déficit médio na limpa. O deslocamento médio de +0,02918 é próximo do previsto pelo teste de escore e do piloto independente com Healpy. O ganho aparece também em A(1−p)² na aditiva, de 0,90656 para 0,93286. A razão de larguras aditiva/limpa ainda vale 1,59. Aumentar a precisão da modelagem espacial não elimina a necessidade de informação sobre a pureza.

**Limites de convergência.** O céu aditivo 1 teve R̂ de 1,01126 para A e 1,01027 para p. Em todos os ajustes, o ESS central mínimo de A foi 472 e o de p foi 388. As duas potências de modos brancos e A(1−p)² tiveram R̂ máximo menor que 1,007. Na aditiva, o ESS/s mediano de A passou de 4,16 para 11,33 e o de p de 3,24 para 10,10. Na limpa, o de A caiu de 14,89 para 12,98. A aceitação da pior cadeia foi 76,95%.

A mistura dos mapas de seleção é mais lenta. No HMC harmônico, R̂ excedeu 1,01 para seeing em 5/12, EBV em 12/12, interação em 2/12 e estrelas em 11/12. Os máximos de EBV e estrelas foram 1,0393 e 1,0503. O ESS mínimo do coeficiente estelar foi 80. Isso impede certificar a convergência conjunta de todo o campo ou usar os coeficientes como medidas finais. As alterações simultâneas da precisão, parametrização e dinâmica também impedem atribuir cada milésimo da diferença a uma única mudança. O escore independente do HMC, as inicializações e os dois cálculos harmônicos sustentam a atribuição principal à aproximação de covariância sob ruído.

[Resultados por parâmetro](../saidas/c11/a100_c11.csv) · [Resultados pareados](../saidas/c11/a100_pareado.csv) · [Log da A100](../saidas/c11/a100/c11.log)

O agregado original de C8 registra médias de 0,9643, 0,9657 e 0,9642 na limpa, não linear e aditiva. São os mesmos quatro céus por família. As doze medições não são independentes.

A energia média de D aplicado ao log dos 50 campos verdadeiros, com a correção de média lognormal, é 0,99955 ± 0,00044 por pixel. A razão de variâncias é 0,99905 ± 0,00099 e a razão dos segundos momentos do contraste é 0,99901 ± 0,00142. A geometria e a janela são as do gerador. A normalização global está correta a essa precisão. [Teste](../scripts/c11_fixo.py) · [Resultados](../saidas/c11/ns256/verdade.csv)

Há um mecanismo para produzir viés mesmo com energia unitária. Calculei a covariância exata C pelos polinômios de Legendre e a aproximação S = D⁻¹ D⁻ᵀ em 12 blocos NESTED de NSIDE 8 com mais de 940 filhos, espaçados em latitude. Reconstituí os condicionais dentro de cada bloco. Diagonalizei S após multiplicar ambos os lados pela raiz da exposição. Com λ os autovalores e t a diagonal de C na mesma base e escala, resolvi a equação de escore esperado Σ λ(t − aλ)/(f + aλ)² = 0. O ruído gaussiano de variância f/e aproxima a observação de Poisson em torno da média.

Com dez antecessores e f = 0, a solução é 1 por construção. Com f = 1, a média de a é 0,97431 e a amplitude A é 0,97277. Com 20, 40 e 64 antecessores, A fica em 0,98722, 0,98158 e 0,97989. Aumentar a vizinhança não assegura convergência rápida. O ruído altera quais modos informam a amplitude e expõe erros de forma espectral. Este cálculo não contém HMC, seleção ou incerteza de p. É um teste de mecanismo, com bordas e verossimilhança simplificadas. [Código](../scripts/c11_traco.py) · [Resultados por bloco](../saidas/c11/traco.csv)

**Teste de inicialização em Poisson.** Fixei a = 1, p = 0 no limpo 0 e integrei com o operador C8, passo 0,25 com jitter, seis passos de dois estágios, e fator 0,6 nos primeiros 15. A variância inicial dividida pela nominal era 0,212 no início C8 e 0,993 na verdade. Nos passos 151 a 300 as duas colunas deram 0,9905 e 0,9911, com aceitação de 98,7% e 96,0%. A energia média de D ficou em 0,99739 e 0,99721. Existe transiente, mas o déficit de energia persiste mesmo começando na verdade. A variância escalar não garante mistura de todos os modos. [Traços](../saidas/c11/ns256/fixo.csv)

A comparação de resoluções reforça o diagnóstico. Em 16 blocos de até 256 pais por grade, com dez vizinhos e integração dos pares de filhos por área, o mesmo escore prevê A de 1,00069 em 64, 1,00008 em 128 e 0,98345 em 256. A diferença para os blocos maiores mostra sensibilidade às bordas. Não se vê nos dois níveis agregados a patologia da grade nativa. [Controle multirresolução](../scripts/c11_resolucoes.py) · [Tabela](../saidas/c11/resolucoes.csv)

Nos quatro limpos da A100, a média em cada quarto da cadeia mista foi 0,9626, 0,9649, 0,9653 e 0,9642. Com o prior calibrado foi 0,9629, 0,9645, 0,9650 e 0,9642. Um transiente residual pode afetar o começo, mas prolongar o trecho final com o mesmo alvo não mostra tendência de recuperar 1.

**Implementação na A100.** Substituí D por uma síntese do próprio espectro gaussiano do gerador, sem recalibrar A nos quatro céus. A parametrização usa coeficientes harmônicos reais e imaginários brancos até ℓ = 767, a mesma janela já presente em Cℓ e gradiente pela transposta da síntese. Os fatores associados de Legendre usam recorrência normalizada, simetria norte/sul e transformação de Bluestein para os anéis HEALPix de comprimentos diferentes. As contagens continuam Poisson por pixel observado. Os 16 coeficientes, antes marginalizados, agora são explícitos, com o mesmo prior. O intercepto é livre, com verificação de distância prática à borda.

A comparação com Healpy em NSIDE 64, permutando todos os pixels, deu erro máximo de 2,8 × 10⁻¹³ na síntese e 1,9 × 10⁻¹² no adjunto. Na resolução nativa validei a recorrência e a síntese em blocos nos 371.337 pixels contra Healpy, com erro máximo de 4,3 × 10⁻¹³ e RMS de 3,1 × 10⁻¹⁴ ([teste](../scripts/c11_nativo.py)). O teste de integração em CPU em NSIDE 16 usou dados mínimos artificiais apenas para verificar a execução. O pacote nativo contém **só 256**, sem verdade nem catálogo real. Gera checkpoints, traços, R̂ por postos dividido e dobrado, ESS central e de caudas de A, a, p, amplitude efetiva, coeficientes e potências latentes em duas faixas. [Pacote A100](../saidas/c11/c11_256.zip) · [Síntese](../scripts/c11_sht.py) · [Amostrador](../scripts/c11_gpu.py) · [Diagnósticos](../scripts/c11_diagnostico.py)

Para reproduzir no Colab, após extrair, executar `python -Bu scripts/c11_gpu.py --fim 1 --familias limpo` e depois `python -Bu scripts/c11_gpu.py`. O segundo comando reaproveita o primeiro. A versão padrão inclui quatro céus por família, prior misto e 400 + 2.000 passos por cadeia. A opção `--prior calibrado` usa as medições simuladas de C8.

**Intervenção no mesmo céu.** Rodei em CPU o modelo livre com prior misto e o espectro exato, usando Healpy para a síntese e o adjunto. Mantive as contagens, a exposição, a base e a parametrização da amplitude. Mudei a representação do campo e a dinâmica do HMC. O passo foi 0,52 com jitter e dois estágios duplos por trajetória. Usei uma cadeia por céu, com 100 + 400 no primeiro e 80 + 200 nos demais. Os erros de Monte Carlo aproximados usam desvio dividido pela raiz do ESS central do traço dividido. Não há R̂ entre cadeias nesses pilotos.

| Céu limpo | A C8 longa | A harmônica | EP de MC | ΔA | Controle espectral |
|---:|---:|---:|---:|---:|---:|
|0|0,95405|0,98338|0,00114|+0,02933|0,99027|
|1|0,95662|0,98460|0,00185|+0,02798|0,98441|
|2|0,97153|1,00129|0,00211|+0,02977|0,99862|
|3|0,97484|1,00710|0,00167|+0,03226|1,01153|
|Média|0,96426|0,99409| |+0,02983|0,99621|

A mudança média é +0,02983 ± 0,00089 pelo erro padrão das quatro diferenças, consistente com a previsão de escala do escore. O controle usa pseudo-Cℓ em faixas de 40 a partir de ℓ = 20, com molde estimado nos outros 46 mocks e pesos proporcionais ao número de modos vezes sinal/(sinal + ruído)². A média espectral desses quatro está no percentil 20 das médias de quartetos dos demais 46. O restante do desvio é compatível com a realização do lote. Os pilotos têm ESS de A entre 22 e 80 e não certificam calibração. [Cadeias resumidas](../saidas/c11/piloto.csv) · [Comparação por ID](../saidas/c11/contraste.csv) · [Controle](../scripts/c11_contraste.py)

## 2. Amplitude e pureza na aditiva

**Meta alcançada em 64 e 128 sob o prior misto.** A A100 completou os mesmos 50 e 32 céus aditivos com o transporte conjunto, quatro cadeias, 400 passos de aquecimento e 4.000 retidos por cadeia. Nos 82 ajustes, A e p ficaram simultaneamente abaixo de 1,01 em R̂. O objetivo era pelo menos 95% por resolução. O C8 original tinha 2.000 passos retidos. A coluna de convergência reflete a mudança de núcleo e a duração maior. A comparação de ESS/s controla o tempo, e os pilotos locais abaixo mantêm o mesmo número de passos.

| NSIDE | Ambos passam em C8 → C11 | R̂ máximo A / p em C11 | ESS/s mediano A | ESS/s mediano p |
|---|---:|---:|---:|---:|
|64|18/50 → 50/50|1,0060 / 1,0074|324 → 918|254 → 701|
|128|6/32 → 32/32|1,0078 / 1,0086|117 → 332|95 → 268|

Calculando a razão de ESS/s por céu antes de tomar a mediana, o ganho em A foi 2,63 [2,48, 2,93] em 64 e 2,81 [2,59, 3,10] em 128. Em p, 2,79 [2,55, 3,05] e 2,54 [2,43, 2,95]. Intervalos de 95% por bootstrap pareado. O ΔA médio foi +0,00013 [−0,00018, +0,00043] e −0,00001 [−0,00039, +0,00038]. A correlação posterior média permanece alta, 0,840 e 0,826. O novo núcleo explora melhor a distribuição.

O prior misto continua insuficiente para o placar científico da aditiva. Com 4.000 retidos, Â é 0,99436 e 0,99353, viés de −0,361 e −0,608 σ_ref, cobertura de 38/50 e 21/32 e custo de largura de 1,915 e 1,850. A tabela da seção 3 mantém os dois lotes originais intactos.

**Limitação dos arquivos.** Da execução nova em 64 e 128, o navegador permitiu recuperar apenas o [CSV compacto por céu](../saidas/c11/orbita_a100/resumo_compacto.csv), arredondado a quatro casas. Conferi os 82 IDs, os priors, as famílias e a consistência de ESS, segundos e ESS/s dentro do arredondamento. Os máximos de R̂ ficam suficientemente abaixo do limite para o arredondamento não alterar o veredito. Esses R̂ e ESS foram calculados no Colab. Não pude recalculá-los localmente, verificar as caudas ou isolar os primeiros 2.000 passos desse lote. Os 516 ajustes de C8 e os 12 harmônicos de C11 têm traços completos. [Resumo das execuções](../saidas/c11/A100.md) · [Bootstrap](../saidas/c11/a100_pareado.csv)

A proposta conjunta amostra p e log s, com s = √a, mantendo fixo (z + pG)/s, onde z é o log da intensidade de galáxias antes de subtrair av/2. Em cada estado calculo o gradiente e a informação de Fisher de Poisson nessas duas direções. A gaussiana local bidimensional fornece a marginal truncada de p com a massa discreta em zero e a condicional de log s. Metropolis usa Poisson exato, prior, jacobiano do intercepto e a densidade reversa recalculada no candidato. O passo de escala centrado de C8 permanece na comparação em 64 e 128. O amostrador harmônico aplica a mesma proposta com coeficientes explícitos. A transformação pretende reduzir autocorrelação, preservando a correlação física da posterior. [Núcleo](../scripts/c11_orbita.py) · [Comparação](../scripts/c11_mistura.py)

**Nas cadeias originais da A100, A(1−p)² já passa no teste de R̂ nos 82 céus aditivos de 64 e 128 sob o prior misto.** A e p separadamente passam juntas em apenas 18/50 e 6/32. A correlação média é 0,838 e 0,826. A direção mal identificada é a separação entre pureza e potência. Com a medição simulada, as correlações caem a 0,262 e 0,328, a média de p fica em 3,003% e 2,967% e ambos passam nos 82 céus. Esse ganho junta informação externa e mudança do núcleo de p em C8.

| NSIDE | Prior C8 | R̂ de A < 1,01 | R̂ de p < 1,01 | ESS/s de A | ESS/s de p | ESS/s de A(1−p)² |
|---:|---|---:|---:|---:|---:|---:|
|64|Misto|27/50|18/50|324|254|2.614|
|64|Calibrado|50/50|50/50|2.434|2.400|2.661|
|128|Misto|11/32|6/32|117|95|534|
|128|Calibrado|32/32|32/32|493|809|520|
|256|Misto|0/4|0/4|4,16|3,24|10,67|
|256|Calibrado|2/4|4/4|11,59|45,55|11,73|

Cada taxa é a mediana entre céus do ESS central dividido pelos segundos dos 20 blocos retidos, somados nos logs originais. As quatro cadeias são simultâneas. Excluí compilação, aquecimento e gravação. [Tempos por céu](../saidas/c11/a100_c8.csv) · [Cálculo](../scripts/c11_a100.py)

**Teste isolado do transporte.** Comparei o núcleo com uma quadratura bidimensional em uma órbita fixa. Com o prior misto a probabilidade exata do átomo foi 0,56674 e a simulada 0,56930 ± 0,00157. Sob o calibrado, a média exata de p foi 0,040536 e a estimada 0,040528 ± 0,000035. O teste também confere o invariante do transporte, cadeias constantes, ESS de AR(1), a reprodução do R̂ de C8 e o pareamento no bootstrap. [Testes](../scripts/c11_validar.py)

**Comparação com o mesmo prior misto.** Repeti o núcleo de C8 e o novo núcleo com a mesma semente, 400 passos descartados e 2.000 retidos em quatro cadeias. Usei os IDs 0–5 em 64 e 0–2 em 128. As três primeiras realizações se repetem nas duas grades. Para separar o custo do algoritmo da concorrência entre processos, cronometrei também dez blocos alternados de cada núcleo, no mesmo processador lógico, após dois blocos de preparação. As taxas controladas dividem o ESS mediano do lote pelo tempo desses blocos extrapolado para 2.000 passos.

| NSIDE | Núcleo | R̂ A e p < 1,01 | ESS de A | ESS de p | ESS/s de A | ESS/s de p |
|---:|---|---:|---:|---:|---:|---:|
|64|C8|2/6|353|277|3,61|2,83|
|64|Conjunto|6/6|1.065|827|11,47|8,90|
|128|C8|0/3|364|268|1,09|0,80|
|128|Conjunto|3/3|900|763|2,86|2,43|

O ESS/s controlado de A aumentou 3,17 vezes em 64 e 2,64 em 128. Usando diretamente o relógio das execuções concorrentes, as medianas passaram de 4,54 para 6,65 e de 0,99 para 3,40. Para p, os valores diretos foram 3,64 para 5,08 e 0,86 para 2,56. O máximo R̂ de A no novo núcleo foi 1,00475 em 64 e 1,00425 em 128. Para p foi 1,00763 e 1,00544. Os nove pilotos isolam o efeito do núcleo a duração fixa. A avaliação da meta de 95% usa o lote da A100 acima. Alterar a dinâmica não resolve por si só o custo de largura imposto pelo prior misto.

[Resultados individuais](../saidas/c11/benchmark.csv) · [Medianas](../saidas/c11/mistura.csv) · [Tempos controlados em 64](../saidas/c11/tempo64.csv) · [Tempos em 128](../saidas/c11/tempo128.csv)

## 3. Cadeias longas de C8

**A calibração simulada não passa em 64 nem em 128.** Recalculei as estatísticas diretamente dos 516 NPZ da A100. Validei os hashes das entradas, os priors calibrados por ID, a forma dos traços, os resumos recebidos e o pareamento. Não excluí cadeias por R̂. Cada céu tem quatro cadeias com 400 passos de aquecimento e 2.000 retidos. Os limites exigem |viés| < 0,2 σ_ref, cobertura inclusiva de 55% a 80% e razão de larguras < 1,20, simultaneamente nas três famílias.

| NSIDE | Prior | Família | Â | Viés / σ_ref | Cobertura | Largura / ref. | Passa |
|---:|---|---|---:|---:|---:|---:|---|
|64|Misto|Limpa|0,99880|−0,077|58%|1,142|Sim|
|64|Misto|Não linear|0,99925|−0,048|64%|1,140|Sim|
|64|Misto|Aditiva|0,99423|−0,369|74%|1,907|Não|
|64|Calibrado|Limpa|0,99676|−0,207|54%|1,005|Não|
|64|Calibrado|Não linear|0,99721|−0,179|58%|1,007|Sim|
|64|Calibrado|Aditiva|0,99586|−0,265|58%|1,058|Não|
|128|Misto|Limpa|0,99722|−0,262|59,4%|1,086|Não|
|128|Misto|Não linear|0,99799|−0,189|65,6%|1,110|Sim|
|128|Misto|Aditiva|0,99355|−0,607|68,8%|1,846|Não|
|128|Calibrado|Limpa|0,99689|−0,292|53,1%|1,024|Não|
|128|Calibrado|Não linear|0,99732|−0,252|62,5%|1,018|Não|
|128|Calibrado|Aditiva|0,99521|−0,450|53,1%|1,102|Não|

O denominador congelado é a referência sem mitigação, com σ_ref de 0,01563 e 0,01063 em 64 e 128. Por isso o custo misto de 1,907 e 1,846 excede o de 1,670 e 1,700 obtido tomando a limpa livre como denominador. O custo aditivo calibrado tem intervalos bootstrap de 95% [1,045, 1,070] e [1,066, 1,137]. A razão calibrado/misto das larguras nos mesmos céus é 0,555 [0,538, 0,572] e 0,597 [0,580, 0,612].

O viés aditivo calibrado tem intervalos de 95% [−0,551, 0,022] e [−0,797, −0,088] em unidades de σ_ref. A diferença de A frente à referência nos mesmos céus é −0,00071 [−0,00168, +0,00022] e −0,00114 [−0,00266, +0,00034]. O resíduo incremental é pequeno frente ao desvio absoluto do lote. A regra congelada incide sobre o viés absoluto. As coberturas da aditiva calibrada correspondem a 29/50 e 17/32 e têm intervalos bootstrap de 44–72% e 34,4–68,8%. O veredito é do lote e não exclui flutuação amostral.

Em 256, a referência congelada inexiste. Nesta seção, os números são os da rodada 8 com o operador original. A cobertura das três famílias é 0/4 em ambos os priors. As médias calibradas são 0,96412, 0,96400 e 0,96450. As razões internas de largura frente à limpa livre são 1,000, 1,016 e 1,117. As mistas são 1,000, 1,178 e 1,665. Os intervalos de reamostragem com quatro céus têm suporte muito limitado.

[Resultados e intervalos por família](../saidas/c11/criterios.csv) · [Contrastes pareados entre priors](../saidas/c11/priors.csv) · [Traços resumidos por céu](../saidas/c11/ceus.csv) · [Tempos e ESS da A100](../saidas/c11/a100_resumo.csv)

A métrica primária usa a referência limpa sem mitigação da rodada 4, os mesmos IDs e os percentis empíricos 16 e 84 das cadeias longas. O [script](../scripts/c11_criterios.py) reamostra 10.000 vezes os céus conjuntamente por resolução, conservando pareamento entre famílias, referência e priors. Mantém σ_ref congelado em cada reamostragem. Para 256, a comparação interna com a limpa livre é apenas descritiva. Faltam uma referência sem mitigação e o mínimo de 30 céus.

## 4. O bin 1 e a resolução

**Quase toda a mudança de variância fatorial vem de pares no mesmo pixel nativo.** Projetei uma vez a base livre na grade 256, subtraí a média ajustada e agreguei os resíduos por soma. Para cada resolução, calculei a soma dos quadrados das somas por pixel menos a contagem observada, normalizada pelo quadrado da densidade média de galáxias. A diferença entre dois níveis consecutivos contém só pares entre filhos distintos e cancela a subtração de Poisson. Dividi cada estatística pela média da mesma operação em 50 mocks limpos. Os desvios abaixo medem a dispersão de um céu nesses mocks.

| Componente | Dados / mocks | Desvio |
|---|---:|---:|
| Dentro de 256 | 1,4876 | 0,0106 |
| Entre filhos 256 do mesmo 128 | 0,9569 | 0,0134 |
| Entre filhos 128 do mesmo 64 | 0,9586 | 0,0233 |
| Total em 128 | 1,1411 | 0,0119 |
| Total em 64 | 1,0345 | 0,0177 |

A contribuição nativa pesa 34,7% no denominador de 128 e 14,4% no de 64. Se apenas esse termo for colocado no valor dos mocks, mantendo os cruzados observados, as razões passam a 0,9719 e 0,9641. A diferença cai de 0,1066 para 0,0078. Isso explica 93% da mudança **nesta estatística**. O HMC dá pesos diferentes aos modos, por isso não transferi essa porcentagem para a diferença de 0,154 do campo. [Decomposição](../scripts/c11_pares.py) · [Resultados](../saidas/c11/pares.csv)

**Teste de pureza sem assumir forma espacial.** Seja R a projeção residual, B a soma nos pais e Q(n) = ‖BRn‖² − Σn. Para excluir d objetos, Q(n−d) ≥ Q(n) − ∇Q·d. Ordenei esse ganho linear por alvo, com a multiplicidade de cada pixel. Fixar o denominador inicial também é conservador enquanto o numerador for positivo. Com a fração DESI acrescida de três desvios, até 4.124 objetos poderiam ser retirados de qualquer lugar. Mesmo nesse limite adversarial a razão nativa não pode cair abaixo de 1,303. Para atingir a média dos mocks seriam necessárias **pelo menos 13.522 exclusões**, 0,956% do bin. A remoção das 477 estrelas confirmadas muda o valor sem correção de 1,48349 para 1,48456. O limite é condicional ao número de intrusos e ao operador linear. Não limita erros de seleção multiplicativos. [Código](../scripts/c11_estrelas.py) · [Limites](../saidas/c11/limites.csv)

**Controle da janela.** Medi pseudo-Cℓ na máscara observada, com a mesma projeção ponderada por exposição e o mesmo agrupamento nos dados e nos 50 céus. Subtraí a contribuição de Poisson incluindo a projeção da média, calculada para taxa proporcional à exposição. São razões de bandas convolvidas com a máscara. A dispersão da diferença usa pares de mocks, sem tratar resoluções como independentes.

| Faixa ℓ | NSIDE 64 | NSIDE 128 | NSIDE 256 |
|---|---:|---:|---:|
|20–139|0,9775|0,9673|0,9667|
|140–179|1,0907|1,0313|1,0258|
|180–239| |1,0942|1,0722|
|240–299| |1,3058|1,2118|
|300–359| |1,4788|1,3501|
|180–359| |1,2573|1,1911|

Em ℓ = 20–139, 128 menos 64 dá −0,0102 ± 0,0044. Em 180–359, 128 excede 256 em 0,0662 ± 0,0077, indicando mistura de escalas perto do limite da grade. Mesmo na grade nativa a diferença entre bandas alta e baixa é +0,2244 ± 0,0222, sem usar D ou HMC. Trocar Gaia pelo molde espectroscópico empírico afeta essa diferença em menos de 0,00001. Uma contribuição branca adicional de aproximadamente 0,27 vezes o ruído de Poisson em 256 reduz o χ² descritivo de 4.069 para 29,9 em oito graus de liberdade. Sobra estrutura. As covariâncias foram estimadas em 50 mocks lineares, sem correção da inversa ou ajuste ao espectro real.

A resolução altera o peso de um excesso muito local que já existe nos dados. A janela amplifica sua entrada nas bandas próximas do corte. A evidência não permite distinguir completamente agrupamento físico de pequena escala ausente da teoria linear truncada, ruído não poissoniano e erros locais da seleção ou da área. A interpretação de A como amplitude cosmológica única fica comprometida. [Bandas e mocks](../saidas/c11/bandas.csv) · [Diferenças](../saidas/c11/diferencas.csv) · [Ajustes](../saidas/c11/forma.csv) · [Código](../scripts/c11_escalas.py)

**O excesso está concentrado abaixo de quatro minutos de arco.** Voltei às coordenadas de 1.414.337 alvos e reproduzi exatamente as contagens nativas. Para cada pixel, sorteei 64 pares uniformes entre os descendentes NESTED, ponderei pela média ajustada ao quadrado dividida por dois e pela correlação 1 + ξ da teoria linear sem janela até ℓ = 767. A integração das posições já inclui a janela. O cálculo supõe área disponível uniforme dentro de cada pixel e é exploratório.

Encontrei 805.608 pares distintos com separação inferior a 4′ no mesmo pixel, contra cerca de 634.267 previstos. O excesso de 171.341 corresponde a 98,7% do excesso líquido em todas as separações dentro do pixel. Em 0,5–1′, a razão é 1,99. Em 4–8′ é 1,016. Mesmo exigindo FRACAREA > 0,97, os valores são 1,87 e 0,999, com 95.111 pares abaixo de 4′ contra 78.421 previstos. Há só nove pares abaixo de um segundo de arco no conjunto inteiro. Uma simples repetição de posições não explica o excesso.

Como cada par entra duas vezes no momento fatorial, descontar 2 × 171.341 no numerador sem correção estelar leva as razões de 1,4835 para 0,9977 em 256, de 1,1379 para 0,9693 em 128 e de 1,0317 para 0,9615 em 64. É uma decomposição diagnóstica com corte escolhido após inspecionar as escalas, sem reaplicar o HMC ou redefinir os critérios. A referência subpixel usa o espectro linear em posições contínuas, enquanto os mocks geram contagens de pixels sem posições internas. [Código](../scripts/c11_subpixel.py) · [Contagens por distância e por corte de área](../saidas/c11/subpixel.csv)

## Reprodução local

Executar na raiz, com o ambiente do projeto, uma thread por processo e caches em `saidas/c11/cache`. O controle em CPU de C8 usa o produto esparso já compilado em `saidas/c4/cache/esparsa.so`. Os ZIPs para CUDA dispensam essa biblioteca.

```bash
mkdir -p saidas/c11/cache
export TMPDIR="$PWD/saidas/c11/cache" XDG_CACHE_HOME="$PWD/saidas/c11/cache"
export MPLCONFIGDIR="$TMPDIR" MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py=.venv/bin/python
for etapa in validar criterios a100 traco resolucoes fixo escalas pares estrelas subpixel; do
    taskset -c 0 "$py" -B "scripts/c11_${etapa}.py"
done
taskset -c 0 "$py" -B scripts/c11_pacote.py
taskset -c 0 "$py" -B scripts/c11_nativo.py
taskset -c 0 "$py" -B scripts/c11_sht.py 64
taskset -c 0 "$py" -B scripts/c11_pacote.py --zip
taskset -c 0 "$py" -B scripts/c11_harmonico.py --passo .52 --L 2 --retidos 400 --aquecer 100
for i in 1 2 3; do
    taskset -c 0 "$py" -B scripts/c11_harmonico.py --i "$i" --passo .52 --L 2 --retidos 200 --aquecer 80
done
for metodo in c8 orbita; do
    taskset -c 0 "$py" -B scripts/c11_mistura.py --cpu --ns 64 --metodo "$metodo" --fim 6
    taskset -c 0 "$py" -B scripts/c11_mistura.py --cpu --ns 128 --metodo "$metodo" --fim 3
done
taskset -c 0 "$py" -B scripts/c11_tempo.py
taskset -c 0 "$py" -B scripts/c11_resultados.py
taskset -c 0 "$py" -B scripts/c11_contraste.py
```

O [pacote adicional da aditiva](../saidas/c11/c11_orbita.zip) usa as entradas de C8 em 64 e 128. A execução em CUDA é `python -Bu scripts/c11_mistura.py --retidos 4000 --saida saidas/c11/orbita_a100`. O script `c11_a100.py` usa o CSV compacto de 4.000 retidos. Se receber os NPZ completos, também calcula as métricas nos primeiros 2.000.
