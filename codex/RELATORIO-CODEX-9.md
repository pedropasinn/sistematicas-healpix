# Recuperação de f_NL nas LRGs Main DR9

**Veredito. Nenhuma configuração recuperou f_NL dentro dos três critérios em todas as famílias obrigatórias.** A projeção de 18 por bin melhora muito a resposta ao seeing, mas falha na contaminação não linear e já apresenta cobertura insuficiente no nulo. O modelo para A da rodada 6 não fica validado para f_NL por essa melhora.

- No nulo limpo em NSIDE 32, a projeção de 18 recuperou **−4,15 com σ = 22,87** no bin 1 e **−2,14 com σ = 4,73** nos quatro bins. O ganho de precisão de 79% veio com coberturas de 47% e 51%, abaixo do piso de 55%.
- Os 18 mapas reduziram a média combinada sob seeing suave de +35,97 para +0,58 com zero injetado. A resposta pareada ainda foi +2,72 ± 0,25. Na família não linear a média ficou em +17,17.
- Os dados reais preferem valores além da faixa calibrada. O primeiro bin satura a grade e o combinado tem máximo exploratório +45 em NSIDE 32. **Não usar esses valores como restrição cosmológica.**

[Recuperação](../saidas/c9/figuras/recuperacao.png) · [Cortes](../saidas/c9/figuras/criterios.png) · [Perfis reais](../saidas/c9/figuras/perfis.png)

## 1. Injeções e controle da teoria

O [plano congelado](../saidas/c9/plano.json) separa as sementes de calibração (39.000–39.255) das de teste (29.000–29.099). Em cada conjunto reutilizei as fases nos três valores de f_NL, 0, +25 e −25. As famílias também compartilham o céu subjacente. A unidade de repetição independente é a semente. Não se devem somar as repetições de famílias e injeções como se fossem céus independentes.

**Resposta de f_NL.** Executei [o gerador de C1](../scripts/gerar_mocks.py) com `--fnl` para cada lote nativo de teste do bin 1, b = 2 e NSIDE 256. Verifiquei a fórmula reimplementando-a com as quatro janelas simultâneas no CAMB. Para cada bin i, a aproximação no redshift médio usa

$$
\Delta b_i = 3 f_{\rm NL} (b_i-p)\,1{,}686\,\Omega_m (H_0/c)^2 /
 [k_i^2 T(k_i)D(z_i)],\qquad k_i=(\ell+1/2)/\chi(z_i).
$$

Usei D(0) = 1, T(0) = 1 e k em Mpc⁻¹. Multipliquei cada espectro ij por (1 + Δbᵢ/bᵢ)(1 + Δbⱼ/bⱼ), inclusive o termo quadrático. Em ℓ = 2 no primeiro bin, Δb = ±1,45304 para ±25. A divergência absoluta máxima em Δb contra C1 ficou abaixo de 6,2 × 10⁻⁸. É uma injeção da dependência de escala do viés local, sem bispectro primordial. A resposta no redshift médio simplifica a projeção radial discutida por [Rezaie et al., seção 3](https://arxiv.org/pdf/2307.01753#page=8).

| Bin | z médio | b adotado | b − p |
|---|---:|---:|---:|
| 1 | 0,4700 | 2,0 | 1,0 |
| 2 | 0,6282 | 2,1 | 1,1 |
| 3 | 0,7910 | 2,2 | 1,2 |
| 4 | 0,9245 | 2,3 | 1,3 |

Fixei p = 1 e adotei os três últimos valores de b como hipóteses de simulação crescentes com z. Eles não foram inferidos dos dados. Os espectros de densidade linear usam PLANCK18 e as quatro janelas Iron combinadas, suavizadas com σ_z = 0,02 como em C1. Reescalei a primeira linha e coluna pela razão de amplitudes do cálculo de C1 e do cálculo simultâneo, com desvio máximo de 6,8 × 10⁻⁶. A janela angular de disco é a de C1.

**Covariância cruzada.** Inverti ξ_G = ln(1 + ξ) elemento a elemento para os dez espectros até ℓ = 767, com quadratura de Gauss–Legendre. Fatorei a matriz 4 × 4 em cada multipolo. A primeira inovação usa exatamente o fluxo aleatório do campo de C1, e as outras três usam fluxos independentes. O bin 1 de teste lê as contagens nativas do próprio gerador. A matriz triangular faz os outros bins compartilharem a realização correspondente. Monopolo e dipolo gaussianos são nulos. Para f_NL = −25 a inversão exigiu truncar em zero as diagonais negativas do bin 3 em ℓ = 3 e do bin 4 em ℓ = 4, anulando os respectivos cruzados gaussianos nesses modos. Não foi necessário reduzir as demais correlações. Entre ℓ = 2 e 63, o maior erro de reconstrução em relação à média geométrica dos picos dos autos é 0,557% no cenário negativo e inferior a 0,000052% nos outros dois. Essa métrica não limita o erro relativo nos mínimos próximos de zero. As tabelas de teoria preservam alvo e reconstrução.

**Contaminações.** Além do limpo usei linear, não linear, halo estelar, degrau Norte, aditiva com 3% de intrusos independentes e duas superfícies de seeing da [rodada 6](RELATORIO-CODEX-6.md). Recalculei o ajuste de contaminação linear de C1 para cada bin. No primeiro bin mantive o desbaste e a superposição por classe de brilho de C6. Nos demais repliquei a resposta total do Sul, com a união das duas classes, como teste de estresse correlacionado entre bins. Não há uma calibração de brilho própria dos bins 2 a 4. A máscara completa mantém o Norte sem injeção de seeing.

As intensidades dos campos são calculadas em NSIDE 256. Para os novos sorteios somei taxas em 64 antes da amostragem Poisson, preservando também a intensidade comum do desbaste pareado. As contagens em 32 são as somas dos filhos em 64. Nos calibradores limpos usei os mesmos quatro campos correlacionados e ruído de Poisson independente por bin. A coleção de teste nunca determina a transferência, a covariância da verossimilhança ou os cortes.

[Teoria e truncamentos](../saidas/c9/teoria.log) · [Gerador correlacionado](../src/fnl/ceus.py) · [Implementação de Δb](../scripts/c9_teoria.py)

## 2. Verossimilhança conjunta e transferência

**Estatística usada.** Comprimi os mapas em pseudoespectros mascarados para tornar viável a covariância dos quatro bins nas duas resoluções. A verossimilhança gaussiana é das bandas. Ela difere da verossimilhança em pixels de C6. Uso as faixas inclusivas 2–4, 5–7, 8–11, 12–17, 18–26, 27–39 e 40–63 em NSIDE 32 e 64. O limite superior idêntico isola o efeito da resolução. Cada banda é uma média com pesos 2ℓ+1. Em cada bin uso a máscara de área fracionária f e normalizo pelo valor médio de f² no céu inteiro. O corte vale para os multipolos medidos. A janela faz entrar potência de outros multipolos, já presente nos céus de calibração. Não interpreto cada banda como um Cℓ de céu cheio.

**Projeções.** Com X centrado e padronizado e W = diag(f), removi do mapa de contraste a componente X(XᵀWX)⁻¹XᵀWδ antes da transformação harmônica. O monopolo é sempre removido por bin. A taxa de normalização das projeções é a fiducial de cada bin. Comparei os 16 mapas e os 18 com P10 r e z centrados no Sul e efeito nulo nas áreas sem cobertura. Na projeção por bin cada amostra tem coeficientes próprios. Na comum, usei a média dos coeficientes ponderada pela densidade média de cada bin. Isso impõe a mesma resposta fracionária nos quatro. A projeção é exata para esses modos lineares aditivos. A subtração de ruído inclui o traço dos modos removidos e os termos cruzados de ruído da projeção comum. O modelo médio e a covariância passam pela mesma projeção. Não usei pesos inversos nesses dois estimadores.

**Pesos e método I.** Ajustei a densidade relativa por regressão linear ponderada por área, separada por bin, com cinco dobras de pais NSIDE 8. Para prever numa dobra excluí também a seguinte, como em C2. Apliquei 1/max(0,05,F̂), renormalizei a média e subtraí o ruído de Poisson com os pesos realizados. Medi R por banda e por f_NL como razão de médias do auto corrigido e do limpo bruto nas sementes de calibração. Para um cruzado ij usei a média geométrica dos dois R e guardei o resíduo de média cruzada, evitando dividir por números próximos de zero. Propaguei R para o lado da previsão, inclusive sua dependência em f_NL. Assim o dado permanece em unidades fixas para todos os parâmetros. O resíduo cruzado faz parte da resposta de sinal. A calibração corrige a resposta nos limpos, sem acesso à família do céu observado.

**Modelo.** Para o bin 1 há sete números, e para o combinado há 70, os quatro autos e os seis cruzados nas sete bandas. Ajustei um único A multiplicativo comum e um único f_NL. Estimei o vetor de médias por método nos três pontos de calibração e interpolei por uma quadrática em f_NL. Esse é o termo de sinal multiplicado por A. Fora de [−25,+25] a previsão é extrapolada. A covariância amostral por ponto usa 20% da matriz inteira e 80% da matriz com os blocos entre bandas zerados. Mantive 100% das covariâncias entre bins dentro de cada banda. Interpolei linearmente as matrizes entre os pontos e mantive a matriz do extremo mais próximo fora deles. A aproximação fixa a covariância em A = 1. O determinante dependente de f_NL entra no ajuste.

**População.** Apliquei [marginalizar de C6](../src/seeing/espectro.py) ao termo completo principal do primeiro bin. Transformei termo e covariância de forma com as mesmas bandas. Multipliquei a variação fracionária em relação ao sinal de C6 pela fração de área coberta e pelo sinal médio do auto do bin 1 de cada configuração em f_NL = 0. Para o vetor t resultante, usei um coeficiente gaussiano 1 ± 1. Somei t à média e J + ttᵀ à covariância, com J obtida das réplicas. É uma aproximação da resposta da janela. Não há calibração de população para os outros bins nem seus cruzados. O termo está presente na inferência dos mocks também, sem injetar uma segunda mudança radial nas contagens de seeing.

**Inferência.** Em cada valor da grade de f_NL de −120 a +120, passo 0,5, maximizei analiticamente em A dentro de [0,15, 2,6]. Adotei o mínimo global de −2 ln L e construí o conjunto Δ(−2 ln L) ≤ 1 para cobertura nominal de 68%. O teste de cobertura verifica diretamente a razão de verossimilhanças no valor injetado e preserva eventuais intervalos desconexos. A meia largura registrada nos CSVs é a do envelope. Em baixos multipolos, a distribuição das potências pode estar longe de gaussiana. Por isso o teste de cobertura e a dispersão entre céus são decisivos.

[Implementação das bandas](../src/fnl/bandas.py) · [Modelo e perfil](../src/fnl/ajuste.py)

## 3. Desenho da comparação tomográfica

Para cada resolução, apliquei as projeções 16 e 18 por bin, os dois ajustes de pesos com transferência e o controle bruto. Na análise conjunta também testei as projeções de 16 e 18 com coeficientes comuns. Isso dá dez configurações do primeiro bin e catorze dos quatro bins. A primeira estatística de cada configuração é o deslocamento médio de f_NL em relação à verdade, em unidades da dispersão amostral na mesma célula. Reporto separadamente o efeito incremental de contaminar o mesmo céu. Esse deslocamento pareado permite distinguir viés do estimador de viés de seleção.

O ganho de precisão de quatro bins é 1 − σ₄/σ₁, com σ medido no teste limpo para cada injeção. Calculei o intervalo percentil de 95% com 4.000 reamostragens dos mesmos índices nos dois ajustes. Ele reflete incerteza de Monte Carlo do teste, condicional à calibração e aos valores de b. Uma dispersão pequena só é útil quando o ajuste também recupera a média e a cobertura.

### Regra de decisão congelada

Cada combinação de resolução, método e conjunto de bins precisa passar simultaneamente em 21 células. São três valores injetados e sete cenários obrigatórios, incluindo o limpo e as duas formas da seleção de seeing. Registro a aditiva à parte porque o modelo não ajusta pureza. Para cada célula exigi os três critérios abaixo.

| Critério | Definição |
|---|---|
| Viés | Valor absoluto da média de f̂_NL menos a verdade, dividido pelo desvio padrão dos 100 ajustes, estritamente abaixo de 0,2 |
| Cobertura | De 55 a 80 dos 100 perfis incluem o valor verdadeiro em Δ(−2 ln L) ≤ 1 |
| Dispersão | Desvio padrão de f̂_NL até 1,2 vez o do bruto limpo na mesma resolução, número de bins e injeção |

Com 100 céus por célula o erro Monte Carlo da média é 0,10σ e o erro binomial em torno de 68% é de aproximadamente 4,7 pontos percentuais. As células são correlacionadas. A regra é operacional, sem ajuste por comparações múltiplas. O plano prioriza a projeção de 18 por bin em 32. Na ausência de aprovação, os perfis reais têm apenas função diagnóstica. Não ajustei nenhuma tolerância depois de olhar as contagens dos testes.

## 4. Recuperação nos céus reservados

**Nenhuma das 24 configurações passa nas 21 células obrigatórias.** O problema já aparece no céu limpo. Para f_NL = 0 e a projeção de 18 por bin em 32, as dispersões são 22,87 e 4,73, mas os intervalos nominais de 68% cobrem apenas 47% e 51%. Há também falhas de seleção, sobretudo na família não linear. Os [57.600 ajustes](../saidas/c9/estimativas.csv) correspondem a 24 configurações × 3 injeções × 8 famílias × 100 sementes.

### 4.1 Precisão e ganho dos quatro bins

A tabela usa projeção de 18 por bin, NSIDE 32 e controles limpos. ± indica EP da média de f̂_NL nos 100 céus. σ é a dispersão entre céus. A última coluna inclui o intervalo bootstrap da redução de σ.

| f_NL injetado | Média bin 1 ± EP | σ₁ | Cobertura 1 | Média conjunta ± EP | σ₄ | Cobertura 4 | Redução de σ [95%] |
|---:|---:|---:|---:|---:|---:|---:|---:|
| −25 | −27,29 ± 1,98 | 19,77 | 61% | −24,92 ± 0,56 | 5,64 | 67% | 71,5% [65,2%, 76,6%] |
| 0 | −4,15 ± 2,29 | 22,87 | 47% | −2,14 ± 0,47 | 4,73 | 51% | 79,3% [74,8%, 83,5%] |
| +25 | +19,37 ± 2,72 | 27,24 | 49% | +23,52 ± 0,71 | 7,13 | 47% | 73,8% [68,9%, 78,0%] |

Em 64 as reduções foram 68,7%, 79,9% e 74,1%. No nulo combinado, σ₄ caiu para 4,41. O ganho é condicional a uma só amplitude e vieses conhecidos. Por exemplo, a correlação amostral das potências dos bins 3 e 4 em 32 é 0,19 em ℓ = 2–4 e 0,23 em 18–26 nos calibradores de f_NL = 0. Entram também os seis espectros cruzados. Tratar as quatro análises como independentes perderia essa informação.

No nulo em 32, a meia largura mediana do perfil de 18 é 18,38 no primeiro bin e 3,27 no conjunto, abaixo das dispersões 22,87 e 4,73. Mesmo o bruto limpo dá médias −6,80 e −1,40, com dispersões 20,88 e 3,19. Há erro de recuperação antes de aplicar os mapas. A simulação de calibração finita, a aproximação gaussiana para poucos modos angulares e o modelo da covariância são candidatos para investigação. O lote atual não isola uma causa única.

[Ganhos e intervalos](../saidas/c9/ganhos.csv) · [Correlações dos autos](../saidas/c9/correlacao.csv) · [Viés e cobertura por injeção](../saidas/c9/figuras/recuperacao.png)

### 4.2 Projeção por bin, comum e pesos

Comparação em f_NL = 0 com quatro bins, NSIDE 32. As quatro últimas colunas são médias de f̂_NL após a respectiva injeção. A razão de dispersões na quinta coluna usa o bruto limpo como denominador.

| Método | Média limpa | σ limpa | Cobertura limpa | σ / σ ref. | Linear | Não linear | Degrau | Seeing suave |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bruto | −1,40 | 3,19 | 61% | 1,00 | +43,98 | +107,89 | +49,15 | +55,07 |
| Projeção 16 por bin | −1,80 | 4,48 | 53% | 1,40 | −1,78 | +18,05 | +1,86 | +35,97 |
| Projeção 18 por bin | −2,14 | 4,73 | 51% | 1,48 | −2,09 | +17,17 | +1,83 | +0,58 |
| Comum 16 | −1,49 | 3,37 | 59% | 1,06 | +20,36 | +16,79 | +1,24 | +31,52 |
| Comum 18 | −1,57 | 3,46 | 59% | 1,08 | +20,46 | +15,77 | +1,48 | +0,37 |
| Pesos 16 + R | −1,88 | 4,58 | 52% | 1,43 | −1,81 | +18,37 | +1,99 | +36,59 |
| Pesos 18 + R | −2,09 | 4,88 | 47% | 1,53 | −2,03 | +17,86 | +1,90 | +0,55 |

A projeção comum com 18 reduz a dispersão de 4,73 para 3,46. Na contaminação linear, que tem coeficientes diferentes por bin, deixa uma média de +20,46 e cobertura nula. A injeção de seeing foi deliberadamente compartilhada entre bins. Nesse caso a restrição comum é muito mais favorável. Para os pesos 18 na banda 2–4, R do primeiro bin vale 0,897, 0,756 e 0,661 para −25, 0 e +25. No quarto, 0,543, 0,765 e 0,548. Em 40–63 os valores já estão entre 1,006 e 1,009. Uma transferência constante ajustada em zero perderia a dependência nos maiores ângulos. Corrigir a resposta média de céus limpos tampouco remove uma seleção desconhecida.

**Separação entre erro do estimador e contaminação.** Com quatro bins, 18 mapas, 32 e f_NL = 0, o incremento pareado da seleção suave é +2,72 ± 0,25. A média final +0,58 resulta da soma desse incremento e do deslocamento −2,14 do limpo. A injeção por células desloca +4,56 ± 0,32. Na não linear o acréscimo é +19,31 ± 0,59 e a cobertura cai a 1%. Na linear, +0,05 ± 0,08. Na aditiva a amplitude média é 0,943, perto de 0,97², e o deslocamento incremental em f_NL é −0,85 ± 0,09. A amplitude livre absorve parte da diluição.

[Transferência por banda, bin e injeção](../saidas/c9/transferencia.csv) · [Figura de R](../saidas/c9/figuras/transferencia.png) · [Contrastes pareados](../saidas/c9/pareados.csv)

### 4.3 Aplicação dos critérios

Número de células que satisfazem simultaneamente viés, cobertura e dispersão, dentre 21. A projeção comum só é distinta em quatro bins.

| Método | 32, bin 1 | 64, bin 1 | 32, quatro bins | 64, quatro bins |
|---|---:|---:|---:|---:|
| Bruto | 0 | 0 | 2 | 2 |
| Projeção 16 por bin | 3 | 3 | 0 | 0 |
| Projeção 18 por bin | 5 | 5 | 0 | 0 |
| Comum 16 | — | — | 0 | 3 |
| Comum 18 | — | — | 1 | 2 |
| Pesos 16 + R | 0 | 3 | 0 | 0 |
| Pesos 18 + R | 3 | 5 | 0 | 0 |

Para 18 por bin em 32, o primeiro bin passa separadamente em 16 células no viés, 5 na cobertura e 12 na dispersão. O combinado passa em 8, 3 e 1, respectivamente. Por exemplo, na não linear com −25 injetado, a média conjunta é +8,58 ± 0,49, um viés de 6,85σ e cobertura zero. Em 16 células do controle bruto fortemente contaminado, todos os 100 máximos saturam a grade. A dispersão é zero e o viés normalizado diverge. Conservei essas células como falhas. Não expandi a grade para tentar produzir uma aprovação.

[Quadro dos cortes](../saidas/c9/figuras/criterios.png) · [576 células, inclusive aditiva](../saidas/c9/criterios.csv) · [Veredito de cada configuração](../saidas/c9/veredito.csv)

## 5. Dados reais e limite da interpretação

**Não há uma estimativa cosmológica aprovada de f_NL.** Apliquei o procedimento pré-especificado de diagnóstico depois de gravar o veredito das simulações. Limitados a [−25,+25], todos os 24 perfis atingem o máximo em +25. Os números além de +25 dependem da extrapolação da média quadrática e de manter a covariância do extremo. O primeiro bin chega à própria borda exploratória +120. Esse número não é limite inferior nem medida de f_NL.

| Projeção 18 por bin | Máximo exploratório de f_NL | Â no máximo | Conjunto nominal Δ ≤ 1, interpolado |
|---|---:|---:|---:|
| 32, bin 1 | borda +120 | 0,9324 | truncado a partir de +117,29 |
| 32, quatro bins | +45,0 | 1,0498 | [+41,31, +48,52] |
| 64, bin 1 | borda +120 | 0,96 | truncado a partir de +118,68 |
| 64, quatro bins | +48,0 | 1,05 | [+44,63, +51,44] |

Em 32, o perfil combinado de 16 por bin tem máximo +42,0. O de 18 comuns chega a +50,5 e o dos pesos 18 corrigidos a +46,0. Desligar o termo de população de C6 não alterou o máximo da projeção 18 na resolução de 0,5 em f_NL. A pequena correção de n(z) do primeiro bin com viés fixo não cobre mudanças de viés ou de população nos demais bins.

**Diagnóstico posterior aos cortes.** Fixei f_NL = +25, o valor calibrado preferido pelos dados, e reajustei A. Na projeção 18 em 32, a forma quadrática dos resíduos do bin 1 é 73,66, contra mediana 5,12 e máximo 15,84 nos 100 limpos de +25 tratados do mesmo modo. Nos quatro bins é 272,42 contra 67,85 e 100,92. Trata-se de uma comparação descritiva no extremo mais favorável da faixa, sem extrapolar probabilidades de cauda.

No primeiro bin, a banda 2–4 dá aproximadamente 2,28 × 10⁻⁴ ante 5,5 × 10⁻⁵ previstos. Os resíduos marginais padronizados são +7,72 nessa banda e +3,76 em 5–7. No ajuste conjunto, os maiores resíduos são o auto do bin 1 (+7,55) e o cruzado 1 × 2 (+3,76) em 2–4, seguidos pelo auto 1 em 5–7 (+3,51). São componentes correlacionadas, sem interpretação como significância de detecção. Mantive as bandas no teste.

**Decisão.** Manter os 18 como controle de desenvolvimento do seeing. Antes de interpretar f_NL, investigar o excesso em ℓ = 2–7 por região, recalibrar a verossimilhança e a cobertura nos próprios limpos e validar em outro lote independente. Para modelar a seleção, o teste não linear deve incluir respostas distintas por bin. Ainda faltam pureza e diluição espacialmente variáveis, incerteza nos vieses b e no parâmetro de resposta p, evolução regional das janelas, distorções no espaço de redshift, magnificação e projeção radial completa do viés de escala. Diferenças de seleção entre campanhas também são documentadas por [Zhou et al., seção 4](https://arxiv.org/pdf/2309.06443#page=15). A família aditiva de 3% só testa um cenário de pureza.

[Perfis reais](../saidas/c9/figuras/perfis.png) · [Dados por configuração](../saidas/c9/dados.csv) · [Grades e amplitudes](../saidas/c9/perfis.npz) · [Controle em +25](../saidas/c9/ajuste_25.csv) · [Resíduos por banda e par](../saidas/c9/residuos.csv)

## 6. Reprodução e controle de qualidade

Executei a análise localmente, com no máximo quatro processos numéricos de uma thread e temporários em `saidas/c9/cache/`. Depois de interrupções SIGTERM, avisei o Claude pelo canal da passagem e deixei uma entrada para Colab. Os resultados reportados vieram da execução local. Os lotes nativos retomaram os arquivos completos e isolaram os parciais. O teste independente identificou uma normalização incorreta na primeira montagem auxiliar dos campos complexos. Corrigi o fator 1/√2, conferi a igualdade com o campo de C1 e refiz todos os céus correlacionados e suas bandas **antes de avaliar os cortes**. O primeiro lote auxiliar ficou segregado em `cache/invalidos/`. Só `ceus_v2/` e `bandas_v2/` entram no pipeline final. A diferença máxima no campo original da semente 29.000 nos três valores foi inferior a 1,2 × 10⁻⁷, compatível com o armazenamento em precisão simples.

Na raiz do projeto são necessários o ambiente científico do repositório, os dados DR9, `saidas/c3/atributos.npz`, `saidas/c6/injecao_mapas.npz` e `saidas/c6/termo_principal_completo.npz`. O [orquestrador](../scripts/c9_pipeline.py) chama o gerador original, monta a teoria, simula e comprime as contagens, avalia os cortes, abre os resultados reais e verifica a análise. A execução incremental reutiliza sementes já concluídas. Mudanças no gerador, insumos ou modelo exigem uma nova árvore de saídas para evitar reaproveitar cálculos antigos.

```bash
.venv/bin/python -B scripts/c9_pipeline.py --jobs 4
```

Para Colab com a árvore montada e as dependências do projeto instaladas, usar o mesmo comando com `python` e a opção `--somente-lote`. Para repetir a inferência local com as saídas prontas, usei o comando abaixo. Ele compara o plano salvo com a [cópia versionável](../src/fnl/plano.json).

```bash
.venv/bin/python -B scripts/c9_pipeline.py --somente-analise
```

Os [oito testes](../saidas/c9/testes.log) passaram na versão final. Verificam lotes e sementes, equivalência com o campo e as contagens nativas, fatoração das covariâncias, anulação de modos e separação de pais, equivalência dos pesos e da potência com as rotinas de referência, reconstrução da transferência, cálculo direto da verossimilhança e aplicação independente dos cortes. Os testes validam a implementação. A cobertura observada reprova o uso científico desta configuração.
