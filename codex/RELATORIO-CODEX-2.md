# LRG Main, bin 1 · revisão e testes do Codex 2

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

1. Corrigir a latitude em `dados.regioes` conforme o Codex 1. Confirmei 9.357 divergências e usei os rótulos de `geometria.npz`. A segunda saída em radianos é longitude.
2. Conciliar o README local, a docstring de `dados`, o comentário e o JSON de `rodar_referencias`. Os percentis 1/50/99 da coluna são 0,874/1,005/1,075 e as 20.488 ausências têm contagem zero. Aplicando a coluna como **peso** obtenho χ² = 764,0. Com o inverso obtenho 12.473,9, igual ao JSON blocado inicial. Sem peso dá 3.808,4. A expressão atual de F no script já dá o sentido de 764,0 após a segunda inversão. Regenerar os dois resumos e confirmar com o cálculo por objeto antes de atribuir unidades físicas à coluna.
3. Corrigir a afirmação de conservação em `metodos`. ⟨F⟩_área = 1 não implica Σ n/F = Σ n. Nos dois boosts a razão é 0,999826 e 1,000092. O fator global cancela em `sobredensidade` e no ruído. Registrar hashes dos dados, dobras, sementes e hiperparâmetros ao reutilizar arquivos F.
4. Tornar configuráveis os dez threads fixos no boosting e na rede. Nesta rodada limitei os dois dentro dos processos de teste.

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
