# Rodada 5 · estimar a seleção só com simulações

**Decisão após os testes.** Manter H como estimador experimental de F. Não usaria seus pesos para inferência cosmológica direta. O prior largo venceu a projeção linear em 4 de 5 famílias e deixou os 50 limpos intactos. Só 1 de 4 famílias não aditivas passou no viés absoluto de A pelo valor central. Na linear, usar o contexto do próprio céu custou 0,313 ± 0,017 σ_ref em relação ao contexto independente. A perda reaparece quando há seleção a corrigir. Fora da base, até detecção em 100% dos céus coexistiu com erro de F de 4,52% para uma injeção de 5%.

## Protocolo registrado antes do treino e das medições

Leitura dos relatórios 2 e 1 concluída. O teste é de desenvolvimento condicionado aos mapas e à máscara conhecidos. As cinco receitas e os resultados anteriores já são públicos dentro do projeto. Nenhum ajuste, normalização de hiperparâmetros ou seleção de checkpoint usará os 50 céus 0–49. O candidato é o **prior largo**. O estreito é uma ablação. Os dois recebem contagens apenas no contexto de inferência, com parâmetros congelados. O alvo é a média da seleção em δ = 0, incluindo intrusos quando presentes. Treinar com o alvo correto não impede o contexto de responder a δ.

1. NSIDE 64, mesmos pais parciais do Codex 2. Soma de contagens, média por área de F e dos 16 mapas. Média entre céus da raiz de ⟨(F̂/F−1)²⟩ por área, com F̂ de média unitária. Ganhar em pelo menos três das cinco famílias contra a projeção linear ponderada em toda a máscara. Mostrar também o linear de cinco dobras com blocos 8. A marginalização da rodada 2 estima A e não fornece diretamente um mapa de pesos.
2. Repetir a tabela do Codex 2 nos dez nulos gaussianos originais e medir em todos os 50 limpos lognormais. Mesmo pseudoespectro, ruído subtraído, razão das médias, ℓ 2–9 e 80–129. Comparar a perturbação em módulo |1−auto corrigido/auto bruto| com a do bloco 8 em ambas as bandas. Reportar também literalmente a remoção com sinal 1−razão e o cruzado com δ. No piloto o bloco **acrescentou** potência na segunda banda. Igualar zero de perda ali não seria estritamente menor que uma perda negativa. Não premiar adição de potência.
3. Para medir A em 64, usar a versão diagonal do momento fatorial da rodada 4. Somar [(n/F̂−e)²−n/F̂²] e dividir por Σ e² Var(δ_pai), e = n̄ f conhecido do simulador. A variância vem da covariância lognormal de todos os pares de filhos, sem ajustar a escala aos 50 céus. σ_ref é o desvio amostral entre seus limpos brutos. Exigir |média(Â)−1| < 0,2 σ_ref em cada uma das quatro não aditivas. Mostrar ainda o deslocamento pareado contra o limpo e o oráculo. Este é um estimador de amplitude de variância, diferente da verossimilhança em 32 da rodada 2.

Reportar estimativas pontuais e erros entre céus, sem contar pixels ou famílias como repetições independentes. Distinguir passar pelo valor central de demonstrar equivalência. Incluir um teste extra de uma função ausente dos dois priors.

## Construção do treino

Banco em blocos retomáveis. Uso o espectro gaussiano e a máscara da rodada 1, com `mocks.campo_lognormal` nas sementes 10.000–11.535 para treino e 11.536–11.919 para calibrar a decisão de não corrigir um céu. Integro os campos nativos nos pais antes de injetar seleção e sortear Poisson localmente. Isso deixa uma diferença real em relação à validação, que injeta nos filhos. A densidade de desenho é fixa em 4,309508059 por pixel nativo cheio. O leitor zera as contagens observadas e descarta o peso publicado antes de construir a base.

Escolhi um codificador de conjunto por momentos e uma mistura de estimadores lineares treinados com simulações. Ele permite medir explicitamente o que falta à base e controlar a resposta no nulo. Usarei um componente estreito de inclinações aleatórias e, no largo, esse mesmo componente e alternativas de ambiente, curvatura, mistura e intrusos. A probabilidade de corrigir um nulo será limitada pelo quantil empírico 99% do escore em simulações de calibração. Sem ajuste posterior nos céus de teste.

## Estimador congelado

A base Q tem 55 colunas independentes em 64. Com w = f/Σ f, vale Qᵀ diag(w) Q = I e Qᵀw = 0. Ela combina os 16 mapas, frações de DES e DECaLS, Gaia suavizado em 0,65°, 1,55° e 2,8°, e por banda g, r, z inclui quadrados, interações e quatro transições suaves. As transformações locais são feitas nos filhos, inclusive a saturação em 3,7 desvios. As regiões e as suavizações de Gaia são informação explícita adicional frente à referência. A densidade Gaia local já está entre os 16 mapas.

- O contexto c = Qᵀ(n/Σ n−w) é uma soma invariante à ordem. O alvo u = Qᵀ diag(w)(F−1) minimiza o erro quadrático por área no subespaço. Escolhi F em escala natural para que a leitura seja linear. O estimador também mede perda de ajuste por restringir a base.
- Inclinações aleatórias em coordenadas ortogonais, ambiente com dois contrastes regionais e halos, três grupos de curvas, combinação geral e seleção fraca com 0,5–8,5% de intrusos proporcionais a Gaia elevada a uma potência aleatória. A tendência multiplicativa é limitada por tanh. Amplitude antes da saturação de 1,2 a 9%, ou 0,2 a 1,5% com intrusos. Nenhum β observado, largura de 1°, degrau Norte isolado ou receita exata da validação é sorteado. Há sobreposição de ingredientes e algumas verdades estão no espaço linear representável.
- Em cada grupo k aprendo Sₖ = média(uuᵀ) e o risco de ruído dos contextos por simulação. N combina 40% de segundo momento no limpo, 40% dos resíduos c−u e 20% da identidade escalada pelo traço médio por coordenada no limpo. A cabeça Sₖ(Sₖ+N)⁻¹c minimiza o risco quadrático com esses momentos, ignorando covariância entre u e o resíduo. A aproximação gaussiana centrada dá o peso de cada grupo por evidência relativa a N, com probabilidades iguais. Só corrijo se o log da razão de mistura superar o máximo de zero e o quantil 99% calibrado. Reconstruo 1+Qû, imponho piso 0,1 e normalizo por área. Não estimo pureza.
- A ablação usa apenas o primeiro grupo no treino e na mistura, mantendo Q. São duas seleções por grupo por campo. O número de campos independentes é o mesmo. Para isolar a falha fora da base, vou projetar uma ondulação em ascensão reta no complemento de Q e do monopolo e injetá-la com RMS de 5% nos pais, com Poisson pareado.

## Treino concluído em CPU

Interrompi após 256 campos e retomei do checkpoint até 1.536. Foram 21.504 combinações de campo e seleção para o largo, das quais 3.072 formam o treino do estreito. Nos 384 nulos separados de calibração, o limiar foi 0 no estreito e 0,22968 no largo, com 0 e 3 ativações, respectivamente. [Configuração e hashes](../saidas/c5/principal/ns64/config.json) · [Log](../saidas/c5/treino.log).

## Teste congelado · resultados em NSIDE 64

**O candidato não passa o conjunto dos critérios.** Melhora F em quatro famílias e preserva os nulos desta amostra. Só o halo passa pelo valor pontual do viés absoluto de A. Um nulo preservado não é evidência suficiente contra vazamento quando o estimador detecta contaminação.

### 1. Recuperação de F

RMS relativo médio em %. Última coluna em pontos percentuais, diferença pareada e um erro padrão. O oráculo tem erro zero por definição. A linha extra não conta no placar.

| Injeção | Bruto | Linear 16 | Bloco 8 | Estreito | Largo | Largo − linear 16 |
|---|---:|---:|---:|---:|---:|---:|
| Linear | 3,222 | 1,124 | 1,481 | **1,086** | 1,251 | +0,127 ± 0,034 |
| Não linear | 6,277 | 2,658 | 2,875 | 2,639 | **0,830** | −1,828 ± 0,027 |
| Halo | 6,267 | 1,313 | 1,642 | 1,281 | **0,660** | −0,653 ± 0,028 |
| Degrau | 2,502 | 1,366 | 1,674 | 1,330 | **0,577** | −0,789 ± 0,028 |
| Aditiva | 1,942 | 1,093 | 1,435 | 1,252 | **0,375** | −0,718 ± 0,025 |
| Ortogonal | 5,033 | 5,162 | 5,292 | 5,033 | 5,033 | −0,129 ± 0,006 |

As diferenças contra linear 16 têm os mesmos sinais nos dois extremos dos intervalos marginais de 95% por bootstrap. O prior largo reconheceu o grupo de curvas z nas 50 não lineares. Para a linear, o grupo de inclinações teve o maior peso só em 28 céus, contra 12 da mistura, 7 da curva r e 3 de ambiente. O prior estreito ajuda quando a forma correta é simples. Deixou 11 das 50 aditivas sem correção. O largo ativou nas 250 injeções principais. Em 33 halos, atribuiu maior peso ao grupo com intrusos. Os grupos não identificam a causa física da seleção.

### 2. Potência no limpo

Remoção em % relativamente ao mesmo céu sem correção, 1 − razão de médias, com um erro padrão pareado. Ambos os estimadores simulados se abstiveram em todos os nulos. A perturbação em módulo é menor nas duas bandas. Pelo sinal literal só a primeira satisfaz a desigualdade estrita, pois em 80–129 o linear com blocos adiciona potência. Se a perda for truncada em zero, há empate nessa banda.

| Lote | ℓ | Auto bloco 8 | Cruzado bloco 8 | Auto e cruzado largo |
|---|---|---:|---:|---:|
| Gaussiano, 10 | 2–9 | +7,561 ± 2,851 | +9,615 ± 2,111 | 0 |
| | 80–129 | −0,247 ± 0,064 | −0,013 ± 0,035 | 0 |
| Lognormal, 50 | 2–9 | +11,911 ± 1,692 | +12,296 ± 1,100 | 0 |
| | 80–129 | −0,265 ± 0,027 | −0,015 ± 0,013 | 0 |

Na normalização pela potência latente usada na tabela da rodada 2, o piloto gaussiano dá auto bruto de 93,63% e 100,04% e bloco 8 de 86,55% e 100,29%. O zero observado na remoção não é um limite populacional. Com 0 ativações em 50 limpos lognormais, o limite binomial superior unilateral de 95% para a frequência ainda é 5,82%.

### 3. Amplitude e sinal em céus contaminados

Traço Σ e² Var(δ_pai) = 4.908.386,94. A média latente é 0,99768. Nos limpos brutos Â = 0,99657 em média, σ_ref = 0,019164 e o orçamento é 0,003833. O limpo já parte de −0,179 σ_ref. Os valores abaixo estão em σ_ref. Δ é o deslocamento frente ao limpo bruto da mesma semente. O oráculo divide pela seleção total conhecida em δ = 0.

| Injeção | Viés linear 16 | Viés estreito | Viés largo ± EP | IC 95% largo | Δ largo ± EP | Δ oráculo |
|---|---:|---:|---:|---:|---:|---:|
| Linear | −0,311 | −0,318 | −0,334 ± 0,138 | [−0,642, −0,069] | −0,155 ± 0,020 | −0,003 |
| Não linear | +0,307 | +0,299 | −0,229 ± 0,137 | [−0,528, +0,035] | −0,050 ± 0,016 | +0,017 |
| Halo | −0,261 | −0,253 | −0,185 ± 0,140 | [−0,485, +0,083] | −0,006 ± 0,010 | +0,011 |
| Degrau | −0,270 | −0,271 | −0,234 ± 0,142 | [−0,543, +0,039] | −0,055 ± 0,010 | −0,004 |
| Aditiva | −3,222 | −3,187 | −3,126 ± 0,132 | [−3,864, −2,664] | −2,947 ± 0,017 | −2,918 |
| Ortogonal | +2,206 | +2,339 | +2,339 ± 0,155 | [+1,985, +2,876] | +2,518 ± 0,054 | −0,021 |

Os quatro deslocamentos pareados não aditivos ficam dentro de 0,2 pelos valores centrais. Isso não substitui o critério absoluto. Nenhum intervalo de viés fica inteiro dentro do orçamento. Tampouco a amostra estabelece que o viés populacional esteja fora dele nas três falhas pontuais. EP usa σ_ref fixo. Os intervalos percentis marginais usam 10.000 reamostragens dos 50 índices, recalculando σ_ref em cada uma.

Mesmo conhecendo F, a aditiva desloca A em −0,0559. A contribuição flutuante vem apenas das galáxias. Após dividir por F, o coeficiente de δ é 0,97/F e varia com o pixel. Na família ortogonal, F = 1 + 0,05 u, onde u é o resíduo padronizado de sen(23 RA) após projetar o monopolo e Q. O desvio da média projetada é nulo por construção. F ficou entre 0,894 e 1,100. Os dois priors deixaram passar os 50 casos. Vencer a referência por fazer menos dano nessa linha não recupera a seleção.

[Figura de diagnóstico](../saidas/c5/principal/ns64/diagnostico.png) · [Resumo e intervalos](../saidas/c5/principal/ns64/resumo.csv) · [Céus individuais](../saidas/c5/principal/ns64/ceus.csv) · [Razões de potência](../saidas/c5/principal/ns64/potencia.csv) · [Espectros por céu](../saidas/c5/principal/ns64/bandas.csv)

## Diagnósticos após o teste · onde quebra

### Trocar a origem dos pesos isola a resposta às próprias contagens

Em cada família os 50 céus têm o mesmo F. Calculei Âᵢⱼ com as contagens i e os pesos estimados no céu j. A média fora da diagonal mede o erro ao aplicar uma estimativa independente do campo e do ruído do céu corrigido. Na diagonal, a distribuição marginal dos pesos é idêntica, mas agora o contexto contém tanto δᵢ quanto o ruído de i. A diferença mede o efeito conjunto dessa dependência. A troca é um controle inviável com um único céu real.

| Família | Oráculo − limpo | Outro − oráculo | Próprio − outro | Próprio − limpo |
|---|---:|---:|---:|---:|
| Linear | −0,003 | +0,161 | −0,313 ± 0,017 | −0,155 |
| Não linear | +0,017 | +0,071 | −0,139 ± 0,011 | −0,050 |
| Halo | +0,011 | +0,043 | −0,060 ± 0,005 | −0,006 |
| Degrau | −0,004 | +0,035 | −0,086 ± 0,008 | −0,055 |
| Aditiva | −2,918 | +0,011 | −0,040 ± 0,004 | −2,947 |

Unidades de σ_ref, EP por jackknife excluindo uma linha e a coluna correspondente a cada vez. O pequeno deslocamento no halo mascara cancelamento. Na linear, a perda de 0,313 σ_ref por dependência é maior que o orçamento, mesmo com treino inteiramente simulado. [Decomposição e EP](../saidas/c5/principal/ns64/troca.csv).

O cruzado com o δ latente mostra que o efeito atinge o sinal. Em ℓ 2–9, a diferença do largo contra o oráculo, em % da potência latente, é −13,85 ± 1,11 na linear, −5,77 ± 0,67 na não linear, −5,17 ± 0,62 no halo, −6,32 ± 0,77 no degrau e −4,37 ± 0,54 na aditiva. Em 80–129 os módulos das cinco médias ficam abaixo de 0,08 ponto. O contexto distingue bem o nulo, mas uma vez ativado interpreta parte da projeção de δ como seleção.

### Interações ausentes sem ortogonalização forçada

Também gerei 50 funções novas nos pais, uma por semente, pelo produto de duas transições tanh centradas, uma em EBV e outra em seeing de banda aleatória, com inclinações e translações contínuas. Repeti cada função em três amplitudes com Poisson pareado. A base Q representa em média só 33,76% da variância dessas funções. É um teste exploratório de funções e campos em conjunto, com os mesmos 50 campos da validação.

| RMS injetado | Ativação estreito / largo | RMS do erro estreito / largo | ΔA bruto | ΔA estreito | ΔA largo | ΔA oráculo |
|---|---:|---:|---:|---:|---:|---:|
| 1% | 0 / 2% | 1,00 / 1,00% | +0,091 | +0,091 | +0,088 ± 0,010 | +0,005 |
| 3% | 22 / 70% | 2,99 / 2,82% | +0,822 | +0,733 | +0,590 ± 0,033 | −0,001 |
| 5% | 98 / 100% | 4,72 / 4,52% | +2,311 | +1,767 | +1,568 ± 0,046 | −0,005 |

ΔA relativo ao limpo bruto em σ_ref. A 1% a regra de decisão quase sempre se abstém. A 5% o largo sempre detecta a tendência e mesmo assim deixa erro de 4,52%. Aumentar sensibilidade não cria as direções que faltam à base. [Funções, ativações e resultados individuais](../saidas/c5/principal/ns64/interacoes.csv).

## Reprodução e entrega

Na raiz com o ambiente do projeto e os 50 mocks originais em `saidas/mocks/bin1`, executei em CPU com duas threads por processo. Os scripts direcionam caches e temporários a `saidas/c5`. A pasta de resultados não é versionada.

```bash
.venv/bin/python -B scripts/c5_treinar_colab.py --ns 64 --dispositivo cpu --parar-apos 256
.venv/bin/python -B scripts/c5_treinar_colab.py --ns 64 --dispositivo cpu
.venv/bin/python -B scripts/c5_validar.py
.venv/bin/python -B scripts/c5_resultados.py
.venv/bin/python -B scripts/c5_diagnosticos.py
.venv/bin/python -B scripts/c5_testes.py
```

Os [seis testes](../saidas/c5/testes.log) passaram. Cobrem invariância à ordem e à escala global das contagens, ortogonalidade adversarial, evidência contra densidades gaussianas, momento fatorial contra soma de Poisson, integridade das 2.100 linhas e 12.600 bandas com reprodução do piloto e igualdade exata entre treino contínuo e retomado em CPU num lote reduzido. Na primeira execução, o teste de permutação pressupunha que a primeira direção de Q sempre ativaria a correção. Isso falhou. Mantive essa direção no teste e verifiquei a ativação em poeira, além da invariância dos dois escores, decisões e mapas. Nenhum modelo foi alterado. Recalculei ainda o espectro sem usar geometria pré-gravada, com os arquivos DESI locais. [Diferença máxima zero](../saidas/c5/camb.log).

### Colab A100

Use a raiz do projeto ou extraia o [pacote de código](../saidas/c5/c5_colab.zip) em diretório persistente no Drive. Selecione GPU e execute a partir dessa raiz. O [script de treino](../scripts/c5_treinar_colab.py) usa NSIDE 256 e CUDA por padrão.

```bash
python -B scripts/c5_treinar_colab.py
```

O treino instala dependências ausentes, usa arquivos locais se disponíveis e baixa os mapas DESI e n(z) ausentes em `saidas/c5/desi`. Gera CAMB e os campos harmônicos em CPU. O banco nativo de 1.920 campos float32 ocupa cerca de 2,85 GB. Na GPU gera seleções e Poisson, projeta os céus e acumula momentos. O ajuste final das pequenas matrizes e o limiar usam CPU. A cada 32 campos salva as estatísticas acumuladas por substituição de arquivo. Cada bloco tem RNG próprio e o mesmo comando retoma a execução com a mesma configuração. Preserve `saidas/c5` entre sessões. Mudanças na assinatura dos dados, no código de treino ou na configuração pedem outro `--nome`. Para inferir, carregue `contexto.npz` e `largo.npz` de `saidas/c5/principal/ns256`, alinhe n a hpix e chame `src.simtreino.modelo.prever(n, w, q, modelo)`. A saída contém F̂, escore, decisão e pesos dos componentes, sempre com uma linha por céu.

O treino dispensa os mocks reservados. A avaliação opcional em 256 requer também pandas, matplotlib, a geometria e as 50 realizações da rodada 1. Rode `scripts/c5_validar.py --ns 256` e depois `scripts/c5_resultados.py --ns 256` com Python. O teste adicional de troca e os testes automatizados são locais em 64. Verifiquei a extração e compilação do pacote e a interface de linha de comando. Não executei o download remoto, a A100 nem os ajustes em 256. O corte de decisão, os erros e a transferência medidos aqui valem para 64.

**Próxima decisão científica.** Em 256, medir o cruzado contra o oráculo também nos céus contaminados, antes de considerar pesos para dados reais. A experiência de troca mostra por que treinar só em simulações não basta. As contagens da inferência carregam justamente os modos que se pretende proteger.
