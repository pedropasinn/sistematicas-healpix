# LRG Main, bin 1 · revisão e testes do Codex 2

**Decisão para a próxima rodada.** Excluir o boosting com dobras aleatórias como correção direta e manter a projeção linear de 16 mapas como referência para A. No piloto de dez nulos em NSIDE 64, trocar pixels por blocos 8 recuperou 41,25 ± 2,01 pontos percentuais de potência em ℓ de 2 a 9. Em NSIDE 256, um único nulo reproduziu uma perda de 6,93% em ℓ de 80 a 129. Falta estimar a média nessa resolução. A amplitude global custa pouco em precisão ao projetar os mapas, mas a contaminação aditiva exige modelar a pureza. Nenhum método está validado para uso cosmológico final.

## 1. Parecer sobre as nove perguntas

### 1.1 Erros, lacunas e auditoria

**O alvo científico deve decidir a correção.** Por ora uso potência em bandas e a amplitude A de um espectro fixo. Uma correção que protege essa amplitude pode destruir justamente os poucos modos que informam PNG local. O plano mistura porcentagens de resíduo, de viés e de erro de parâmetros sem definir seus denominadores. A afirmação universal sobre inexistência de trabalhos com contexto espacial ou inferência não linear também excede a busca apresentada.

- A regressão de densidade aprende F(s)[1 + E(δ | s)] no caso multiplicativo. Separar os fatores exige hipóteses ou informação auxiliar. Repetir o treino com mais sementes só reduz a variabilidade de otimização. Poisson condicional serve para contagens inteiras. Depois de integrar δ há sobredispersão e covariância espacial.
- A intensidade de G pode ficar negativa para δ gaussiano. Para contagens usaria um campo positivo com espectro recalibrado e modelaria intrusos à parte. Na versão aditiva gaussiana a aproximação é sobre o contraste agregado. Variar o espectro e restringir a flexibilidade de F é essencial à identificação.
- O menor erro preditivo em pixels retirados pode premiar a previsão do próprio sinal. Blocos reduzem a vizinhança compartilhada, deixam modos longos comuns e introduzem extrapolação. Separaria desempenho em novos céus, novas campanhas e novos pixels. Escolha de variáveis, parada e cortes entram em toda repetição. Contar cada dobra como um céu inflaria a precisão.
- Os 128 grupos de densidade compartilham galáxias, média estimada e atributos correlacionados. O erro rel/√N ignora clustering e a dispersão de pesos. Comparar χ² com 128 ou chamar 21 de “abaixo do ruído” sem a distribuição após o ajuste é injustificado. Para 50 céus a covariância amostral desses grupos tem posto ≤49.
- A divisão por f_sky efetivo não desfaz a mistura de multipolos. Máscara, janela, monopolo estimado e ruído devem passar pelo mesmo operador nos modelos e nos céus. O termo branco de `ruido_poisson` confere para pesos fixos, média fixa e quadratura ideal. Segue de Var(fδ) = w²λ/n̄² e do teorema da adição. Estimar a média projeta o ruído e ajustar pesos aprende parte dele. Mesmo H com diagonal zero cria HNHᵀ. Mediria a resposta do ruído separadamente.
- RING e NESTED codificam proximidade parcial, sem dinâmica temporal. Para exposições, datas podem entrar no modelo de conjuntos. Uma deriva coerente da câmera pode exigir histórico de outros campos. Os centros de CCD do Codex 1 dão uma aproximação da cobertura, insuficiente para estabelecer detecção individual. Começaria no Sul e validaria área e rejeições.

**Pedidos ao coordenador**, com valores da cópia inicial e [auditoria reproduzível](../saidas/c2/auditoria.json).

1. A latitude em `dados.regioes` foi corrigida pelo coordenador durante a rodada (commit 6facc82). Confirmei 9.357 divergências antes da correção e usei os rótulos de `geometria.npz`. A segunda saída em radianos é longitude. Repeti a comparação com o leitor corrigido e obtive zero divergências.
2. Conciliar o README local, a docstring de `dados`, o comentário e o JSON de `rodar_referencias`. Os percentis 1/50/99 da coluna são 0,874/1,005/1,075 e as 20.488 ausências têm contagem zero. Aplicando a coluna como **peso** obtenho χ² = 764,0. Com o inverso obtenho 12.473,9, igual ao JSON blocado inicial. Sem peso dá 3.808,4. A expressão atual de F no script já dá o sentido de 764,0 após a segunda inversão. Ao fim da rodada ambos os resumos já mostravam 764,0. Confirmar com o cálculo por objeto antes de atribuir unidades físicas à coluna.
3. Corrigir a afirmação de conservação em `metodos`. ⟨F⟩_área = 1 não implica Σ n/F = Σ n. Nos dois boosts a razão é 0,999826 e 1,000092. O fator global cancela em `sobredensidade` e no ruído. Registrar hashes dos dados, dobras, sementes e hiperparâmetros ao reutilizar arquivos F.
4. Os dez threads fixos no boosting e na rede foram tornados configuráveis pelo coordenador durante a rodada. Limitei os dois dentro dos processos de teste para funcionar também com a versão inicial.

### 1.2 Desempate

Com Claude no **G linear como controle quantitativo**. O custo de marginalizar modos é mensurável e o determinante importa. A identidade gaussiana em si é conhecida e não justifica uma alegação de novidade. Com o parecer anterior quanto a adiar E até perfis estelares, bordas e anéis falharem em escalas resolvidas. Testaria então uma camada rasa com exclusão maior que o campo receptivo. Cortaria J. Uma expressão simples pode reproduzir fielmente um peso enviesado.

### 1.3 Substituição da tabela de ganhos

Retiro **todas** as faixas percentuais a priori. O viés de C pode cruzar zero, tornando a razão de vieses singular. Compararia diferenças pareadas em unidades de σ de um céu limpo, potência cruzada com δ, erro de seleção e largura a cobertura validada. Estas são previsões condicionais testáveis.

| Método | Sistemática residual | Sinal e precisão |
|---|---|---|
| A | Pequena se o gerador estiver na base, grande sob limiares | Poucos coeficientes ainda podem apagar um modo crucial |
| A′ | Boa aposta para respostas suaves, depende das interações | Variar penalidade e medir graus de liberdade efetivos |
| B | Captura limiares com suporte | A capacidade de localizar pode dominar o ganho |
| D | Pode piorar nas bordas ou em campanhas exclusivas | Pode trocar supressão por potência adicional |
| E | Ganho exige informação espacial resolvida | Mais caminhos para identificar a posição |
| F | Depende da informação incremental das visitas sobre o coadd | Exigir transferência entre campanhas com mesmo suporte |
| G | Um prior estreito errado deixa viés | Marginalizar modos custa informação frente ao modelo conhecido |
| H | Excelente dentro do simulador pode falhar em outra família | Quantificar erro de transporte e de adaptação |
| I | Não muda o mapa | Corrige a média se calibrada, sem recuperar modos perdidos |
| J | Herda o alvo e adiciona aproximação | Nenhuma razão para presumir ganho de precisão |

K e L são diagnósticos. Em K também há seleção do lado galáctico e primeiros planos do lado da lente. L pode falhar mesmo com densidade média perfeitamente plana.

### 1.4 Três meses

Semanas 1–2 para alvo, cegamento, máscara, validação de área e teoria pela janela. 3–4 para mocks, oráculos e confronto de máscara, projeção e pesos lineares. 5–6 para GAM, rede pequena e boosting com a mesma seleção de mapas e as três geometrias, incluindo campanhas inteiras. 7–8 para composição, mapa omitido e resposta a injeções de potência. 9–10 para G linear e calibração dos dois melhores, com perturbações simétricas e fases comuns. 11–12 para teste reservado, cobertura, validação externa e redação. Se houver injeções ou reduções repetidas, antecipá-las e tirar a rede mais cara. Cortaria H genérico, G neural, E, J e a LSTM deste ciclo.

### 1.5 Teste adversarial

As cinco famílias fixam amplitudes e padrões. A linear é ajustada nos próprios dados e as estrelas suavizadas podem ter excelente proxy local. Novas sementes testam variação de δ condicionada a esses padrões. **Acrescentaria um mapa de poeira endógeno**. Gerar conjuntamente o traçador e outra projeção extragaláctica correlacionada u. Construir s_obs = poeira + α B u com feixe B, mantendo F dependente só da poeira original. Reservar α, feixe e correlação para teste, inclusive F = 1. Comparar com o mesmo contaminante de fases independentes e com poeira limpa. Blocos não removem uma correlação física. Premiar também a identificação de modos sem solução. Acrescentaria mudança de composição a densidade fixa, erros de área, famílias misturadas e variação de cosmologia.

### 1.6 Critérios antes do teste final

Conservaria o limite de 0,2σ_ref para viés absoluto **e** deslocamento pareado em cada cenário plausível, com limites simultâneos de 95% por reamostragem de céus inteiros e máximo entre cenários. Fixaria σ_ref pela dispersão limpa sem pesos na área original. Exigiria também que o teste global pré-calibrado de bandas e cruzados reservados não rejeite a 5%, com controle familiar. Para cobertura exigiria intervalos de confiança de 95% inteiramente dentro de 68% ± 4 pontos e 95% ± 2 pontos. Planejaria pelo menos 1.537 céus se o desvio for σ_ref e a meta for semilargura marginal de 0,05σ_ref, aumentando para simultaneidade. Preferir o mais simples salvo limite superior de 95% da razão de erros quadráticos médios abaixo de 0,90. Incerteza excessiva deixa o teste inconclusivo. Estes lotes e dados já vistos são desenvolvimento.

### 1.7 Aposta nova

**Medir migração entre amostras com reduções perturbadas do mesmo campo.** Em áreas profundas, congelar uma lista de origem, perturbar artificialmente zeroponto e PSF em sentidos opostos e reaplicar a seleção completa, incluindo a classe “perdido”. Estimar uma matriz de transição por cor, magnitude e redshift com incerteza entre campos. Transportar para novas áreas e prever a mudança dos auto e cruzados tomográficos via mistura das populações. Calibrar os vieses das classes com dados externos. O risco é que misturas de imagens e condições extremas não se transportem. Refutação rápida em um campo inteiro retido com duas reduções reais, exigindo prever as transições e o deslocamento pareado de A dentro de 0,2σ_ref. Sem lista de origem confiável faltam os objetos perdidos em ambas.

### 1.8 Literatura complementar verificada

- [Cornish et al., MNRAS 2026](https://arxiv.org/abs/2510.19912) tratam deprojeção diretamente em catálogos, alteração do ruído e transferência por simulação. Relevante para separar os termos de I e para a cautela em ℓ muito baixo.
- [Cheshire, Bruton e Shiveshwarkar, preprint de novembro de 2026](https://arxiv.org/abs/2611.26864) testam seleção por critérios de informação e bases não lineares em mocks tipo SPHEREx. É um concorrente concreto de A′ e da eliminação regressiva.
- [Kong et al., versão de janeiro de 2026](https://arxiv.org/abs/2506.09481), já no parecer anterior, fundamentam L e explicam por que testes cruzados com mapas podem falhar. As duas referências anteriores são adicionais também àquele parecer.

### 1.9 Perguntas ao físico

Primeiro, qual observável, intervalo de escalas e orçamento de viés precisam ser protegidos? Em seguida, há catálogo individual e seleção reproduzível com campos profundos ou visitas repetidas do mesmo céu? A primeira resposta define a função de perda científica. A segunda decide se é possível medir seleção e composição independentemente do campo. Pediria ainda a origem dos aleatórios, pesos já aplicados, área efetiva, resolução, densidade, bins, origem dos mapas e sobreposição entre câmeras.

## 2. Geometria de validação e vazamento

### 2.1 Os mapas localizam o pixel

Treinei um regressor de um vizinho mais próximo para o vetor unitário de posição em NSIDE 256. Usei distância euclidiana nos 16 atributos padronizados no treino. A separação angular evita a descontinuidade de RA em zero. Mesmos 40.000 alvos sorteados sem reposição nas quatro geometrias, sem coordenadas de entrada. O controle sorteia um vizinho uniforme no treino da divisão por pixels. As dobras reproduzem `rodar_referencias`, com semente 42, cinco grupos e exclusão tanto do teste k como da validação k+1. As proporções 60/20/20 são nominais em blocos.

| Divisão | Mediana angular | P90 | Até 1° | Até 5° | Pai 8 | Pai 16 | Pai 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Acaso | 87,49° | 148,53° | 0,013% | 0,41% | 0,28% | 0,07% | 0,008% |
| Pixel | 0,33° | 4,84° | 78,75% | 90,19% | 82,02% | 74,23% | 63,18% |
| Bloco 4 | 13,12° | 71,94° | 5,05% | 19,01% | — | — | — |
| Bloco 8 | 8,22° | 54,26° | 9,88% | 32,26% | — | — | — |
| Bloco 16 | 4,89° | 32,31° | 18,87% | 50,60% | 24,73% | — | — |

**Existe uma impressão digital espacial forte.** Os traços são acertos impossíveis por construção para um vizinho cujo pai inteiro foi excluído. A comparação angular é informativa também nesses casos. Esse regressor demonstra que há informação disponível. Para saber se cada ajuste a explora é preciso medir a resposta ao sinal.

[Resultados de posição](../saidas/c2/posicao.json)

### 2.2 Protocolo dos testes com contagens

Gerei δ gaussiano via `synfast` em NSIDE 256 com o CAMB do Codex 1, janela incluída, b = 2, ℓ ≤ 191 e desvio teórico 0,2501. O corte limita a cauda não física. Usei Poisson de média 4,309508 f max(1+δ,0), F = 1 e mantive o δ original como verdade. Sementes independentes 730000+i e 830000+i. O segundo lote usa os arquivos pareados do Codex 1, com o campo lognormal, a contagem limpa e as cinco injeções. O código verifica a igualdade exata da máscara e da área. Em cada família e céu, todas as dobras e métodos recebem as mesmas contagens.

No piloto local agreguei para NSIDE 64, somando contagens e áreas e fazendo média dos mapas e de δ por área. Mantive todos os 23.838 pais observados. As 5 dobras e o treino passam por `prever_fora_da_dobra`. A quadrática inclui quadrados individuais. Para limitar o custo usei 200 árvores como teto e mínimo de 125 pixels por folha, mantendo a área nominal de 2.000 pixels finos. Na rede usei uma semente, até 25 épocas, paciência 6 e lote 1.024. Tanto a resolução como a capacidade de ajuste mudam a resposta. Os resultados do piloto só quantificam esses procedimentos.

Para cada céu, calculo o pseudoespectro de fδ, dividindo pelo mesmo f_sky efetivo e usando a mesma máscara nos dois lados. Centro a verdade como (1+δ)/(1+⟨δ⟩_área)−1. Subtraio o ruído de `espectro` só no auto de contagens. Também cruzo o campo corrigido com o latente. Em cada banda a média é uniforme em ℓ e a razão R é de médias sobre céus. Para X e V emparelhados, EP(R) = sd(X−RV)/(√n média(V)). Uso o mesmo cálculo para diferenças entre geometrias com denominador comum e quantil t bilateral nas barras. São intervalos marginais aproximados. A unidade de repetição é o céu, com uma só partição por geometria.

### 2.3 Resultado nulo e veredito

**Sim, há vazamento de sinal.** Ele é forte nas maiores escalas, depende da capacidade do modelo e diminui com blocos grandes. É possível obter uma queda de potência semelhante à real sem qualquer sistemática. A fração exata dos 8,51% observados que é cosmológica permanece desconhecida.

No **teste adicional em NSIDE 256**, treinei o boosting original com até 2.000 árvores e folha mínima de 2.000, alterando só o limite de threads. Um único nulo, i = 0, custou 493 s de ajuste e medição em um processo. A tabela compara **depois / antes**, incluindo ruído subtraído em ambos os autos. No cruzado o denominador também é o cruzado antes da correção. As colunas reais usam os F salvos pelo coordenador.

| ℓ | Real pixel | Real bloco 8 | Nulo pixel | Nulo bloco 8 | Cruzado nulo pixel | Cruzado nulo bloco 8 |
|---|---:|---:|---:|---:|---:|---:|
| 2–9 | 0,104 | 0,410 | 0,205 | 0,879 | 0,357 | 0,929 |
| 10–19 | 0,482 | 0,930 | 0,493 | 0,999 | 0,659 | 0,998 |
| 20–49 | 0,742 | 1,015 | 0,773 | 1,007 | 0,865 | 1,002 |
| 50–79 | 0,867 | 1,008 | 0,864 | 1,001 | 0,925 | 1,000 |
| 80–129 | 0,915 | 1,001 | 0,931 | 1,000 | 0,961 | 1,000 |
| 130–179 | 0,945 | 0,997 | 0,969 | 1,001 | 0,983 | 1,000 |

Na faixa 80–129 o nulo perdeu 6,93% no auto e 3,88% no cruzado com pixels, contra 0,005% e 0,016% com blocos. A queda do cruzado mostra perda de sinal coerente mesmo sem usar uma subtração de Poisson. A mudança de geometria também muda a parada antecipada e o suporte dos atributos. O experimento mede o efeito conjunto dessas mudanças. Um céu demonstra o mecanismo e não fixa a transferência média. Em 2–9 até o bloco 8 suprimiu potência. A diferença com o céu real é especialmente grande nessa banda.

[Figura em 256](../saidas/c2/figuras/nativo.png) · [Comparação](../saidas/c2/nativo/comparacao.csv) · [Espectros da semente 0](../saidas/c2/nativo/00000_gauss.csv)

No **piloto em NSIDE 64**, estes são 100 × ⟨auto⟩/⟨verdade⟩, em %, com dez nulos i = 0…9. O valor 100 indica recuperação média. Entre 3.713.370 taxas nativas, 109 foram truncadas a zero. A banda superior é sensível à janela e à resolução.

| Método | Divisão | 2–9 | 10–19 | 20–49 | 50–79 | 80–129 | 130–179 |
|---|---|---:|---:|---:|---:|---:|---:|
| Sem ajuste | — | 93,6 | 100,8 | 100,2 | 99,9 | 100,0 | 100,6 |
| Linear | Pixel | 80,8 | 99,0 | 100,1 | 99,9 | 100,2 | 101,0 |
| | 4 | 96,4 | 104,9 | 101,2 | 100,3 | 100,2 | 100,8 |
| | 8 | 86,6 | 103,0 | 101,5 | 100,2 | 100,3 | 100,8 |
| | 16 | 83,0 | 100,5 | 101,3 | 100,3 | 100,3 | 100,8 |
| Quadrática | Pixel | 73,6 | 97,3 | 99,8 | 99,9 | 100,5 | 101,4 |
| | 4 | 101,1 | 107,4 | 101,9 | 100,6 | 100,6 | 101,1 |
| | 8 | 82,3 | 103,9 | 102,3 | 100,5 | 100,6 | 101,1 |
| | 16 | 77,2 | 99,7 | 101,8 | 100,8 | 100,7 | 101,0 |
| Boosting | Pixel | 41,1 | 79,7 | 94,1 | 98,5 | 100,8 | 103,2 |
| | 4 | 87,4 | 101,7 | 100,5 | 99,9 | 100,1 | 100,6 |
| | 8 | 82,4 | 100,6 | 100,6 | 99,9 | 100,1 | 100,7 |
| | 16 | 72,8 | 96,8 | 100,5 | 100,4 | 100,3 | 100,8 |
| Rede | Pixel | 73,8 | 97,8 | 99,8 | 99,9 | 100,6 | 101,6 |
| | 4 | 104,1 | 109,7 | 102,4 | 100,5 | 100,6 | 101,3 |
| | 8 | 81,7 | 106,0 | 102,7 | 100,5 | 100,6 | 101,1 |
| | 16 | 76,3 | 100,8 | 101,9 | 100,8 | 100,6 | 101,3 |

Para o boosting, **bloco 8 menos pixel** em 2–9 dá +41,25 ± 2,01 pontos no auto e +32,46 ± 1,90 no cruzado, aqui com 1 EP. Em 20–49 dá +6,53 ± 0,23 e +3,52 ± 0,12. Em 80–129 dá −0,62 ± 0,09 e +0,04 ± 0,05. O treino abreviado em 64 perde a assinatura de 80–129 vista em 256. Extrapolar uma calibração do primeiro para o segundo seria um erro.

Para uma semilargura marginal de 95% de um ponto percentual no contraste pareado do auto, planejar n ≈ (1,96 sd/0,01)². Em 2–9 o piloto sugere cerca de 156 céus e em 10–19 cerca de 24. Em 256 começaria com 30 pares para reestimar a dispersão e variaria sementes de partição dentro do céu. Para o critério cosmológico usaria o orçamento da seção 1.6. Repetir mil vezes um único céu não resolve o problema.

### 2.4 Teste direto do operador linear

Em NSIDE 32, escrevo Z para os mapas centrados pela média do treino T da dobra, W = diag(f) e J para o teste. A derivada da tendência prevista é Z_J (Z_Tᵀ W_T Z_T)⁻¹ Z_Tᵀ W_T y_T. O intercepto desaparece porque a densidade de treino também foi estimada em T. Empilho os cinco blocos e centro a previsão na área total, obtendo H = UVᵀ com 80 colunas nos fatores. Antes desse último centramento o próprio pixel tem alavancagem zero. Para S já centrada na área, a previsão completa é

    S_corr = S − H S − S Hᵀ + H S Hᵀ.

Calculei a diferença matricial com os fatores, sem aproximação de posto adicional. Projetei tanto S quanto a diferença nos núcleos de Legendre mascarados. Neste teste controlado usei apenas sinal, CAMB até 95 com suavização adicional de disco em 32, centramento linear e quadratura direta (iter=0). Comparei com 512 sorteios harmônicos independentes aplicando o operador. A derivada numérica do ajuste real concorda com Hy a menos de 6 × 10⁻⁹ no teste. Isto valida o limite linear, sem supor que a divisão por F seja linear em contraste finito.

| ℓ | Teoria pixel | Simulação pixel ± EP | Teoria bloco 8 | Simulação bloco 8 ± EP |
|---|---:|---:|---:|---:|
| 2–9 | 0,8681 | 0,8708 ± 0,0041 | 0,9207 | 0,9229 ± 0,0045 |
| 10–19 | 0,9846 | 0,9849 ± 0,0007 | 1,0249 | 1,0242 ± 0,0011 |
| 20–49 | 1,0003 | 1,0001 ± 0,0002 | 1,0141 | 1,0139 ± 0,0003 |
| 50–79 | 1,0062 | 1,0063 ± 0,0001 | 1,0053 | 1,0052 ± 0,0001 |

O maior afastamento é 1,3 EP. **Blocos podem acrescentar potência** em bandas onde os termos cruzados deixam de compensar HSHᵀ. Escolher a geometria pela proximidade do auto a 1 pode premiar cancelamento.

[Figura de posição e teoria](../saidas/c2/figuras/posicao_teoria.png) · [Previsões e simulação](../saidas/c2/teoria.csv)

### 2.5 Céus contaminados

Completei as 70 combinações de família e semente, com 1.120 ajustes externos de cinco dobras e os controles. Conferi 7.440 linhas individuais e 744 resumos, cada um com dez céus. O segundo lote tem dez campos lognormais subjacentes, cada um com seis versões. Os padrões de F são fixos. A métrica direta é a raiz da média por área do quadrado de (F/F̂)/⟨F/F̂⟩_área − 1, calculada para δ = 0. Cada célula de método mostra a média em % para **pixel → bloco 8**.

| Injeção | Bruto | Linear | Quadrática | Boosting | Rede |
|---|---:|---:|---:|---:|---:|
| Limpo | 0 | 1,30 → 1,46 | 1,80 → 2,09 | 2,55 → 0,54 | 1,99 → 2,25 |
| Linear | 3,35 | 1,29 → 1,46 | 1,79 → 2,09 | 2,87 → 2,43 | 2,32 → 2,53 |
| Não linear | 5,98 | 2,74 → 2,87 | 6,16 → 6,47 | 2,87 → 2,72 | 2,76 → 2,92 |
| Halo | 5,57 | 1,50 → 1,64 | 1,89 → 2,17 | 2,75 → 2,51 | 2,20 → 2,44 |
| Degrau | 2,57 | 1,51 → 1,65 | 1,90 → 2,19 | 2,63 → 1,87 | 2,02 → 2,24 |
| Aditiva | 2,02 | 1,26 → 1,42 | 1,74 → 2,03 | 2,51 → 1,68 | 2,03 → 2,27 |

**A geometria muda o resíduo, em direções opostas conforme o método.** Para o boosting a redução varia de 0,16 ± 0,03 ponto na não linear a 0,83 ± 0,04 na aditiva. Para a linear o resíduo cresce de 0,13 a 0,17 ponto. As diferenças da quadrática na não linear são imprecisas. A resolução, a semente e a parada são parte da definição do método.

O teste de potência em 2–9 expõe um cancelamento. No halo, o auto do boosting com bloco 8 dá 1,031 da verdade e o cruzado dá apenas 0,780. Frente à contagem limpa sem pesos, o deslocamento líquido do auto em unidades da potência latente é +0,079. Ele soma −0,066 de ajustar o céu limpo e +0,145 de contaminar e reajustar. Com pixels o auto fica em 0,462 e o cruzado em 0,627. O inverso de F conhecido dá 0,949 no auto, perto de 0,952 do limpo bruto. A média de F nos filhos não desfaz perfeitamente a modulação dentro do pai. Na aditiva, mesmo o inverso de F deixa o auto em 0,900, pois os intrusos diluem o contraste.

**Recomendação**. Descartar o boosting com dobras aleatórias como correção direta nas grandes escalas. Manter blocos 4 e 8 como candidatos para treino e calibrar a resposta completa por escala em céus independentes. Não escolher pela menor tendência de densidade nem adotar blocos como garantia de recuperação.

[Figura dos nulos](../saidas/c2/figuras/piloto_nulos.png) · [Resíduos nas cinco famílias](../saidas/c2/figuras/piloto_residuos.png) · [Todas as bandas e erros](../saidas/c2/piloto/resumo.csv). No CSV, bloco 0 indica pixels e −1 indica controle. A coluna ell é o limite inferior. total compara com a contagem limpa bruta, injecao compara com a mesma correção no limpo e dif_auto compara bloco com pixel, sempre dividindo pela média latente.

## 3. Inferência conjunta linear gaussiana

**Para A, a projeção dos 16 mapas é barata.** Em nulos gaussianos a meia largura cresceu 0,15% e com prior empírico cresceu 0,12%. O prior de três mapas economiza pouco e deixa mais viés em algumas injeções. A marginalização de 16 mapas supera os pesos lineares no teste não linear, mas não há vencedor universal. Nenhum dos seis procedimentos passou em todas as famílias.

### 3.1 O que foi ajustado

Somei as 1.414.337 contagens e as áreas dentro de 6.157 pais de NSIDE 32. Calculei as médias dos mapas com pesos de área. Incluí pais parciais, com f de 0,00334 a 0,97416. A escala de densidade é a média do bin real, também usada para gerar os mocks. Defini y = n/(n̄ f) − 1 com essa escala fixa e marginalizei um monopolo com prior plano em todos os casos. Assim o monopolo estimado não é tratado como um modo cosmológico medido.

- **Amplitude**. A multiplica a potência CAMB do bin 1, b = 2, densidade linear, A injetada = 1. Usei o corte 191 nos gaussianos e 767 nos lognormais e nos dados. Não ajustei f_NL. Esse parâmetro dependeria especialmente da modelagem dos menores multipolos, da resposta do traçador e das projeções radiais.
- **Sinal**. Construí S por soma de Legendre de (2ℓ+1) Cℓ Pℓ(cos θ)/(4π). Até 4° entre centroides, inclusive na diagonal, somei explicitamente os pares de filhos 256, com pesos de área e o Cℓ já com janela nativa. Para separações maiores usei os centroides reais e a janela de disco equivalente do pai ao quadrado. É uma aproximação para a forma e a cobertura dos pixels distantes. A matriz é densa e os menores autovalores após dividir pelo ruído são positivos, 0,0134 e 0,0974.
- **Ruído**. N é diagonal com 1/(n̄ f). É a variância de referência do nulo. A verossimilhança gaussiana não captura as caudas de Poisson nos pais pequenos, a covariância não gaussiana lognormal, a modulação Fδ nem a mudança local do ruído por F ou pelos pesos. Os testes pareados medem também o custo dessas aproximações.
- **Modelos**. Ajustei C(A) = AS + N + XΛXᵀ. Sem ajuste omite X. Projeção integra 16 coeficientes com prior plano. Para o prior de média zero, padronizei X por área e estimei a dispersão amostral de cada coeficiente linear entre Norte, DES e DECaLS com médias próprias e escala de atributos comum. Usei Λ diagonal, congelada nos mocks. A restrição de três mapas usa só EBV, estrelas e GALDEPTH_Z, com desvios de 0,0311, 0,0092 e 0,2629. Três regiões dão só dois graus de liberdade para cada variância. A colinearidade de profundidades produz desvios de até 0,36. Esse prior é fraco e reutiliza os dados reais. Não constitui calibração externa.
- **Pesos de referência**. Reajustei a regressão linear nos mesmos pais em cinco dobras, por pixel e por bloco 8. Dividi n por F̂, reescalei o total para Σ n, e ajustei A com a mesma verossimilhança sem X. São pesos diretos sem calibração de resposta. As conclusões sobre pesos se limitam a esse procedimento.
- **Cálculo**. Diagonalizei N⁻¹ᐟ² S N⁻¹ᐟ² uma vez por espectro. Na base transformada, D = I + A diag(d), Z contém o monopolo e os mapas, G = ZᵀD⁻¹Z + precisão do prior, q = ZᵀD⁻¹y. Minimizei log|D| + log|G| + yᵀD⁻¹y − qᵀG⁻¹q. Mantive log|G| também na projeção dura. Comparei curvas dentro de cada modelo, sem comparar constantes de priors impróprios entre modelos. Usei grade de 0,15 a 2,595, passo 0,015, interpolação cúbica e raízes para Δ(−2 log L) = 1. A largura citada é metade do intervalo.

### 3.2 Custo e calibração

São 50 gaussianos independentes e 50 lognormais independentes com as seis versões de cada um, sementes 0…49. Os primeiros dez de cada lote são os da seção 2. A coluna de custo compara a largura média com o nulo sem mitigação do mesmo lote. A dispersão é medida entre céus. Cobertura é a fração de intervalos que contêm A = 1.

| Método | Largura gauss. | Custo | Dispersão | Cobertura | Largura logn. limpa | Custo | Dispersão | Cobertura |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sem ajuste | 0,02174 | — | 0,02152 | 72% | 0,02153 | — | 0,02589 | 56% |
| Projeção | 0,02177 | +0,15% | 0,02166 | 70% | 0,02156 | +0,13% | 0,02601 | 60% |
| Prior 16 | 0,02176 | +0,12% | 0,02164 | 70% | 0,02155 | +0,10% | 0,02598 | 60% |
| Prior 3 | 0,02174 | +0,02% | 0,02156 | 72% | 0,02153 | +0,02% | 0,02594 | 56% |
| Peso pixel | 0,02188 | +0,64% | 0,02153 | 66% | 0,02166 | +0,59% | 0,02653 | 62% |
| Peso bloco 8 | 0,02187 | +0,59% | 0,02164 | 68% | 0,02165 | +0,56% | 0,02682 | 58% |

Não traduziria esses custos em erro de f_NL. A amplitude global usa milhares de modos. Para os lognormais limpos a dispersão é cerca de 20% maior que a meia largura nominal, inclusive sem mitigação. Cinquenta céus dão erro padrão de cerca de 7 pontos na cobertura próxima a 68%. As larguras reais abaixo são condicionais ao modelo e precisam de calibração.

### 3.3 Viés, pesos e limites da aproximação

Viés médio ⟨Â⟩ − 1. O erro padrão marginal varia de 0,0030 a 0,0040. A tabela completa inclui as incertezas individuais e os deslocamentos pareados.

| Família | Sem ajuste | Projeção | Prior 16 | Prior 3 | Peso pixel | Peso bloco 8 |
|---|---:|---:|---:|---:|---:|---:|
| Gaussiana | −0,0016 | −0,0015 | −0,0017 | −0,0017 | +0,0055 | +0,0056 |
| Lognormal limpa | −0,0043 | −0,0044 | −0,0046 | −0,0043 | +0,0022 | +0,0025 |
| Linear | +0,0294 | +0,0005 | +0,0004 | +0,0106 | +0,0020 | +0,0022 |
| Não linear | +0,0905 | +0,0040 | +0,0038 | +0,0094 | +0,0196 | +0,0206 |
| Halo | +0,0688 | −0,0093 | −0,0085 | −0,0084 | +0,0085 | +0,0089 |
| Degrau | +0,0204 | −0,0028 | −0,0030 | +0,0113 | +0,0035 | +0,0037 |
| Aditiva | −0,0526 | −0,0631 | −0,0631 | −0,0628 | −0,0597 | −0,0595 |

- **Nulos**. Frente ao mesmo gaussiano bruto, peso pixel desloca A em +0,00713 ± 0,00032, cerca de 0,33σ_ref. Com prior 16, −0,00009 ± 0,00018. Nos lognormais limpos o deslocamento dos pesos de pixel é +0,00650 ± 0,00039. A média absoluta aparentemente melhor nesse lote resulta em parte do cancelamento com o desvio do limpo.
- **Não linear**. Com prior 16 o erro quadrático médio equivale a 0,632 do peso pixel, intervalo de 95% [0,512, 0,787], e 0,595 do peso blocado [0,475, 0,749]. Usei 10.000 reamostragens pareadas de céus, intervalos percentis marginais. Apesar do ganho, o deslocamento pareado do prior frente ao limpo é +0,00809 ± 0,00068, acima do orçamento de 0,00518. Na linear a razão contra peso pixel é 0,966 [0,908, 1,036]. Falta evidência de vantagem geral.
- **Aditiva**. Com 3% de intrusos independentes, a flutuação cosmológica é multiplicada por 0,97. A potência esperada muda por 0,97² − 1 = −0,0591. O deslocamento pareado da projeção é −0,05880 ± 0,00046. Remover a tendência média deixa a diluição praticamente intacta. A cobertura cai para 6% com os ajustes e o prior 16 tem erro quadrático médio 1,097 vez o do peso pixel [1,075, 1,124]. Estimar pureza e a modulação do contraste é prioritário.

[Figura de A](../saidas/c2/figuras/conjunta.png) · [Resumo com cobertura, viés e largura](../saidas/c2/conjunta/resumo.csv) · [Comparações pareadas](../saidas/c2/conjunta/comparacoes.csv) · [Priors](../saidas/c2/conjunta/lognormal.json)

### 3.4 Dados reais

| Método | Â | Intervalo nominal |
|---|---:|---:|
| Sem ajuste | 1,0222 | [1,0006, 1,0445] |
| Projeção | 1,0005 | [0,9791, 1,0223] |
| Prior 16 | 1,0002 | [0,9789, 1,0221] |
| Prior 3 | 1,0084 | [0,9869, 1,0304] |
| Peso pixel | 1,0013 | [0,9800, 1,0232] |
| Peso bloco 8 | 1,0088 | [0,9873, 1,0307] |

A projeção desloca a amplitude em −0,0218 frente aos dados brutos. São estimativas fortemente correlacionadas. A proximidade de 1 não estabelece a cosmologia verdadeira. **Usaria a projeção de 16 mapas como referência de desenvolvimento**, por dispensar o prior estimado em só três regiões e custar quase o mesmo. Antes de inferência física, modelaria a pureza, variaria o espectro e validaria a cobertura em lote reservado. O ganho nesta amplitude não autoriza extrapolar para outras escalas ou parâmetros.

[Valores reais](../saidas/c2/conjunta/dados.csv) · [Gaussianos](../saidas/c2/conjunta/gauss.csv) · [Lognormais e dados](../saidas/c2/conjunta/lognormal.csv)

## 4. Reprodução e verificações

Na raiz, em Linux, com a árvore de dados e os mocks do Codex 1 presentes. Os scripts limitam threads e usam `saidas/c2/cache` para temporários. O piloto pode ser retomado por arquivo de céu e família. Os CSV e figuras ficam em `saidas/c2/`, ignorada pelo Git. Em outra cópia é preciso regenerar as saídas. A auditoria da posição usa as previsões reais salvas em `saidas/referencias*/F_boost.npy` para a parte do boosting.

```bash
.venv/bin/python -B scripts/c2_vazamento.py --processos 3
.venv/bin/python -B scripts/c2_vazamento.py --nome nativo --ns 256 --completo \
  --familias gauss --metodos boost --geometrias 0 8 --quantidade 1 --processos 1
.venv/bin/python -B scripts/c2_resultados.py --etapas posicao teoria figura resumo nativo
C2_THREADS=1 .venv/bin/python -B scripts/c2_conjunta.py
.venv/bin/python -B scripts/c2_testes.py
```

O treino em 256 com todas as combinações requer horas de CPU. Em Colab Linux, com o repositório e `dados/lrg_xcorr` montados como na raiz, instalar as dependências se necessário e executar as linhas seguintes em uma célula de shell. Usar o lote já montado com os mesmos arquivos do Codex 1. Para a etapa independente, trocar o diretório de mocks, início e quantidade pelos do lote reservado e usar um novo nome de saída. Para refazer o resumo de A sem diagonalizar novamente, usar `--resumir` no script da conjunta. Para treinar cada modelo uso uma inicialização, inclusive na rede. O ensemble de três sementes do script real é um procedimento diferente.

```bash
python -m pip install numpy scipy pandas matplotlib healpy fitsio astropy lightgbm torch
python -B scripts/c2_vazamento.py --nome completo256 --ns 256 --completo \
  --processos 2 --inicio 0 --quantidade 10 --mocks saidas/mocks/bin1
python -B scripts/c2_resultados.py --nome completo256 --etapas resumo
```

O resumo pressupõe um lote completo e pareado. Ao alterar hiperparâmetros, entradas ou versão dos modelos, escolher outro `--nome`. Os cinco [testes numéricos](../saidas/c2/testes.log) cobrem conservação ao rebaixar, separação de pais, derivada e propagação por H, soma explícita dos filhos próximos e comparação com a verossimilhança no complemento ortogonal em matriz pequena. O último teste exige acordo de 10⁻¹⁰ nas diferenças de −2 log L.
