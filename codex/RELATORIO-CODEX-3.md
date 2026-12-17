# LRG Main, bin 1 · exposições e composição da amostra

**Resultado conjunto.** Os resumos das visitas ajudam a prever a densidade. Ainda assim, nos extremos do seeing das visitas em z, o boosting com 46 entradas deixa uma diferença de −1,44 ± 0,23 ponto percentual na fração de galáxias mais fracas. A mudança estimada de n(z) equivale a cerca de −0,5% no C₁₀₀ local entre esses extremos no Sul, sob viés constante. A estimativa se reduz ao separar as campanhas. [Comparação antes e depois dos pesos](../saidas/c3/figuras/pesos_composicao.png)

## 1. O que as visitas DECam acrescentam

**Há informação preditiva além dos 16 mapas. Eu testaria primeiro dois quantis de seeing e manteria a projeção de 16 mapas como referência cosmológica.** No Sul, os percentis 10 de seeing em r e z capturaram 87% do ganho preditivo do GAM com os 30 atributos extras. Transferir de DES para DECaLS piorou os três modelos. Os testes não justificam adotar agora o modelo completo por exposição F nem aplicar diretamente os novos pesos à ciência.

### 1.1 Amostra e comparações

Mantive NSIDE 256. Dos 274.767 pixels do Sul, 274.459 têm todos os atributos finitos. A máscara comum cobre 12.800,75 dos 12.808,84 deg² iniciais e contém 1.045.017 LRGs. Os 308 pixels excluídos representam 0,063% da área. DECaLS contribui com 178.212 pixels e DES com 96.247. Não selecionei pixels pela contagem. Conferi a ordem RING e a igualdade de índices, regiões e áreas entre as entradas correspondentes.

Aos 16 mapas acrescentei dez valores por banda g, r, z. São os percentis 10, 50 e 90 de seeing e de profundidade de galáxias, número de visitas aceitas, fração rejeitada e desvios padrão de MJD e massa de ar. Recalculei este último pelo índice de CCDs de `saidas/exposicoes`, uma visita por expnum e centro de pixel, priorizando o CCD aceito. As estatísticas das visitas usam ccd_cuts = 0. A fração rejeitada inclui o corte de profundidade. Persistem as limitações de cobertura parcial e máscaras internas do índice original.

Usei cinco dobras de pais NSIDE 8, semente 42, equilibradas em tamanho, GALDEPTH_Z e EBV por `src.dobras`. Os 353 pais do Sul foram mantidos inteiros. Para cada teste reservei a dobra seguinte para validação e treinei nas outras três. Na transferência reservei o destino inteiro para teste, a dobra 0 da origem para validação e as outras quatro da origem para treino. Cada destino tem sua própria média de densidade. Esse teste mede a variação interna, sem testar o monopolo entre regiões.

- Regressão linear ponderada por área e boosting de Poisson usam `src.metodos`. O boosting tem até 2.000 árvores, parada após 50 rodadas sem melhora e uma semente. Não houve redução de resolução ou de capacidade.
- O GAM de Poisson usa o logaritmo do produto da área pela densidade média como termo fixo, intercepto livre e splines lineares com caudas constantes. Os nós distintos vêm dos percentis 1, 10, 30, 50, 70, 90 e 99 do treino. A matriz de penalização por atributo é 500 DᵀD + 50 I, com D de primeiras diferenças. É uma implementação desta rodada, com os mesmos parâmetros nos dois conjuntos de mapas. Calculei as colunas dos vários céus em lote, com gradiente próprio e precondicionador comum.
- Medi χ² diagonal como em `src.espectro`, retirando bins vazios por empates nos mapas discretos. São 128 bins nos 16 atributos e 220 nos 30 extras no Sul. Mapas correlacionados compartilham objetos e estrutura. O número de bins não é o valor esperado do χ². Nos nulos ajustei novamente cada modelo.
- Para avaliar previsão fora do treino também somei n log F̂ − n̄ f(F̂−1), com F̂ normalizada por área no destino. Quanto maior, melhor. A incerteza descritiva na diferença de pontuação por área vem de excluir um pai 8 por vez, mantendo previsões fixas e reescalando para a área total. Não inclui novo treino ou variância entre universos.

### 1.2 Dados reais em blocos

| Ajuste | χ² nos 16 | χ² nos extras | χ² médio nulo nos extras | Ganho de log-verossimilhança sobre uniforme |
|---|---:|---:|---:|---:|
| Bruto | 2.820 | 8.986 | 870 | 0 |
| Linear 16 | 664 | 8.892 | 707 | 452 |
| Linear 46 | 2.497 | 2.898 | 620 | 3.119 |
| GAM 16 | 239 | 9.248 | 639 | 187 |
| GAM 46 | 539 | 503 | 260 | 4.960 |
| Boosting 16 | 370 | 8.908 | 818 | 526 |
| Boosting 46 | 291 | 352 | 756 | 7.927 |

Somar os 30 atributos melhorou a pontuação em 2.667 ± 363 na linear, 4.772 ± 545 no GAM e 7.401 ± 566 no boosting. O GAM 16 quase achata as tendências nos 16 atributos e deixa χ² de 2.303 em seeing_q10_r e 2.402 em seeing_q10_z. Com 46 entradas esses valores caem para 12,4 e 11,8. O boosting 46 chega a 10,2 e 4,3. Seu χ² total nos extras fica até abaixo dos nulos reajustados, motivo para conferir a resposta cosmológica.

**Ablação exploratória.** Selecionei os dois percentis após ver os resíduos. Com 18 mapas, o ganho do GAM sobre o uniforme foi 4.357. A fração incremental é (4.357−187)/(4.960−187) ≈ 87%. Sobra χ² de 2.129 nos extras e 518 nos mapas base. Os dois mapas são candidatos para teste independente. O ganho não identifica se a causa é PSF, seleção, calibração ou outra variável espacial associada.

[Curvas de seeing](../saidas/c3/figuras/seeing.png) · [Ablação](../saidas/c3/exposicoes/ablacao.csv) · [χ² por mapa, incluindo nulos](../saidas/c3/exposicoes/mapas.csv) · [Figura comparativa](../saidas/c3/figuras/exposicoes_chi.png)

### 1.3 Potência e perda no céu limpo

Fiz os mesmos ajustes nas contagens limpas dos dez mocks lognormais 0–9 do Codex 1, pareados entre configurações. Usei pseudo-Cℓ com f, mesma máscara e subtração do ruído de Poisson para pesos fixos, média uniforme em cada banda. A perda é 100 × (1 − média corrigida / média sem peso), em %. Valor negativo indica potência adicionada. Para os erros usei o método delta com covariância pareada. A figura usa o quantil t de nove graus de liberdade. Também cruzei cada mapa com o δ latente, sem subtrair ruído nesse cruzado.

| Ajuste | Nulo 2–9 ± EP | Cruzado nulo 2–9 | Nulo 80–129 | Dados 2–9 | Dados 10–19 | Dados 20–49 | Dados 50–79 | Dados 80–129 | Dados 130–199 | Dados 200–299 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear 16 | 8,65 ± 2,71 | 8,23 | −0,19 | 35,81 | −2,78 | 0,93 | 0,72 | 0,69 | 0,37 | 0,35 |
| Linear 46 | 14,49 ± 2,99 | 13,55 | −0,44 | −118,53 | −24,09 | 4,10 | 5,22 | 5,19 | 5,88 | 6,80 |
| GAM 16 | 16,55 ± 2,96 | 20,85 | −0,73 | 46,74 | −11,81 | −1,83 | 0,04 | 0,66 | 0,28 | −0,01 |
| GAM 46 | 25,88 ± 3,86 | 29,40 | −1,30 | 5,01 | −42,51 | 2,93 | 6,49 | 6,36 | 8,18 | 9,92 |
| Boosting 16 | 8,07 ± 1,56 | 4,18 | −0,07 | 55,39 | 2,68 | 0,46 | 0,34 | 0,48 | 0,37 | 0,16 |
| Boosting 46 | 9,24 ± 2,17 | 4,80 | −0,04 | 35,55 | −7,78 | 12,39 | 12,88 | 10,78 | 11,55 | 13,02 |

Em 2–9 o custo incremental pareado dos extras é +5,84 ± 2,53 pontos na linear, +9,34 ± 4,11 no GAM e +1,17 ± 1,20 no boosting. O GAM 18 remove 17,57%, perto dos 16,55% iniciais. Em 80–129 a perda de 10,78% nos dados com boosting 46 não aparece nos nulos. Isso tampouco prova que toda essa potência seja espúria. O ajuste adaptativo pode explorar mais graus de liberdade na presença de seleção real. A resposta do ruído, a janela e o acoplamento de modos também limitam a interpretação.

[Potências absolutas, razões e erros em todas as bandas](../saidas/c3/exposicoes/potencias.csv) · [Perda nos nulos](../saidas/c3/figuras/exposicoes_nulos.png)

### 1.4 Transferência entre regiões

| Origem → destino | Método | Δ pontuação 46−16 ± EP | χ² extras 16 → 46 | Perda nula 2–9 com 46 |
|---|---|---:|---:|---:|
| DES → DECaLS | Linear | −24.462 ± 1.890 | 3.472 → 111.144 | −319% |
| | GAM | −25.273 ± 1.760 | 4.374 → 126.327 | −220% |
| | Boosting | −2.972 ± 489 | 3.933 → 31.741 | −6% |
| DECaLS → DES | Linear | +1.246 ± 196 | 11.592 → 7.053 | −54% |
| | GAM | +2.693 ± 256 | 13.870 → 4.826 | −185% |
| | Boosting | +3.284 ± 300 | 12.699 → 4.718 | −5% |

A extrapolação é extrema. Em GALDEPTH_R, 97,5% da área de DECaLS e 98,4% da de DES ficam fora do intervalo entre os percentis 1 e 99 do treino oposto. No sentido DES → DECaLS a previsão linear 46 vai de 0,051 a 4,289 depois de normalizada. A falha permanece com o GAM 18, cuja pontuação no destino é −22.304 frente ao uniforme. A diferença de suporte persiste mesmo com menos atributos.

**Decisão.** Usar os percentis como diagnóstico e testar efeitos separados por região com regularização. Antes de um modelo de conjuntos por exposição, exigir ganho contra os resumos nos mesmos campos, teste em campanhas retidas com suporte comparável e recuperação de sinal com seleção injetada. A regressão linear por pesos desta tabela difere da projeção na verossimilhança da rodada anterior. A recomendação de manter essa projeção como controle se refere à amplitude A.

[Resumo por destino](../saidas/c3/exposicoes/resumo.csv) · [Suporte](../saidas/c3/exposicoes/suporte.csv) · [Faixas das previsões](../saidas/c3/exposicoes/faixa_F.csv) · [Atributos e dobras](../saidas/c3/atributos.npz)

## 2. Mudança de população

### 2.1 Catálogo e desenho do teste

Usei o catálogo Main DR9, bin tomográfico 1. O [README do DESI](https://data.desi.lbl.gov/public/papers/c3/lrg_xcorr_2023/v1/catalogs/README.txt) descreve a correspondência linha a linha com os arquivos de fotometria e photo-z. No início da análise, o catálogo de posições ainda não estava disponível na pasta de dados. Baixei a cópia pública para `saidas/c3/cache`, junto com uma cópia auxiliar do arquivo de photo-z. A fotometria chegou à pasta compartilhada durante a rodada. Ao fim dos downloads compartilhados, confirmei que os dois FITS auxiliares são idênticos byte a byte aos da pasta de dados. Verifiquei o tamanho dos FITS, o número de linhas, a igualdade do photo-z mediano e do EBV entre as tabelas correspondentes.

Com pz_bin = 1, lrg_mask = 0 e PIXEL_NOBS ≥ 2 nas três bandas, as 1.414.337 galáxias em 371.337 pixels válidos reproduzem **exatamente** as contagens do mapa, inclusive zeros. No Sul mantive a máscara comum da seção 1. Há resultados separados para DECaLS, DES, Norte e a área completa. Os dois mapas por visita entram apenas no Sul e nas suas sub-regiões.

Usei magnitudes AB de fluxo corrigido pela transmissão da Via Láctea, m = 22,5 − 2,5 log₁₀(fluxo/transmissão), conforme as [colunas do DR9](https://www.legacysurvey.org/dr9/files/). Descartei 2.607 objetos sem magnitude g utilizável somente nas estatísticas de g e g−r. As outras grandezas mantêm todos os objetos. Photo-z é a mediana individual, e σ_photoz é Z_PHOT_STD. A média das medianas não mede diretamente a média do redshift verdadeiro.

Dividi cada mapa em quintis de área útil em cada região, preservando empates. Q5 tem valores maiores, o que significa maior profundidade em magnitude, pior seeing em segundos de arco ou maior extinção. Medi as distribuições por objeto e a densidade por área. Reporto Q5 menos Q1, com erro jackknife excluindo o mesmo pai NSIDE 8 dos dois extremos. Limites de quintis fixos. A comparação regional refaz os quintis localmente, logo os limites físicos variam.

Calculei D de Kolmogorov–Smirnov nos valores individuais. Para a significância usei uma versão em 100 limiares quantílicos, com 3.999 sorteios de sinais ±1 sobre as contribuições centradas dos blocos às duas distribuições acumuladas. Cada bloco recebe o mesmo sinal nos dois grupos. Corrigi os testes pelo método de Holm dentro de cada região. A resolução mínima de p antes da correção é 0,00025. Modos maiores que os blocos ainda podem correlacioná-los. Reporto tamanho de efeito junto com significância e trato os mapas de visitas como exploratórios.

### 2.2 Quais distribuições mudam

No Sul, 54 das 81 comparações passam o corte de 5% após Holm. A magnitude z, as cores g−r e z−W1 e a dispersão individual de photo-z mudam nos nove mapas. Para a distribuição das medianas de photo-z, só o P10 de seeing em z passa esse corte. As médias abaixo estão em milésimos de redshift ou em milimagnitudes, com um erro padrão (EP) por blocos. D usa a escala de 0 a 1.

| Mapa no Sul | Δ photo-z × 1.000 | D de photo-z | Δ σ_photoz × 1.000 | Δ m_z (mmag) | Δ (z−W1) (mmag) |
|---|---:|---:|---:|---:|---:|
| Profundidade g | −0,04 ± 0,34 | 0,0055 | −1,36 ± 0,19 | +7,9 ± 2,7 | +15,7 ± 1,5 |
| Profundidade r | +0,13 ± 0,36 | 0,0036 | −1,45 ± 0,18 | +9,2 ± 2,9 | +15,7 ± 1,6 |
| Profundidade z | 0,00 ± 0,34 | 0,0018 | −1,18 ± 0,20 | +13,2 ± 3,0 | +17,9 ± 1,7 |
| PSF g | +0,01 ± 0,32 | 0,0037 | +0,69 ± 0,19 | −15,7 ± 2,8 | −10,5 ± 1,6 |
| PSF r | +0,10 ± 0,31 | 0,0031 | −0,20 ± 0,20 | −11,1 ± 2,7 | −11,4 ± 1,5 |
| PSF z | −1,07 ± 0,36 | 0,0141 | +0,26 ± 0,23 | −5,0 ± 3,1 | −7,0 ± 1,8 |
| E(B−V) | +0,15 ± 0,37 | 0,0033 | +2,01 ± 0,21 | −4,1 ± 3,3 | −5,2 ± 2,0 |
| P10 de seeing r | −0,74 ± 0,29 | 0,0085 | −0,90 ± 0,20 | −30,8 ± 3,0 | −17,9 ± 1,6 |
| P10 de seeing z | −1,20 ± 0,33 | 0,0146 | −0,50 ± 0,21 | −30,6 ± 2,9 | −19,4 ± 1,7 |

A maior profundidade z vem acompanhada de um deslocamento em cor (D = 0,0338 em z−W1) e redução na dispersão de photo-z (D = 0,0520). A média de photo-z fica estável. Para E(B−V) cresce a dispersão de photo-z (D = 0,0417). Esses três testes têm p ajustado de 0,02025. Mudanças de ruído e calibração fotométrica podem produzir parte dessas diferenças na amostra observada.

**A geografia importa.** Ao juntar Norte e Sul, seis dos sete mapas de coadd e extinção apresentam diferença de distribuição de photo-z após Holm. Por exemplo, o deslocamento médio com profundidade g é −0,00397 no conjunto, −0,00004 no Sul e +0,00040 no Norte. Para o P10 de seeing z, o deslocamento no Sul (p ajustado = 0,02025) tem o mesmo sinal em DECaLS (−0,00115 ± 0,00039) e DES (−0,00183 ± 0,00057). Nos testes separados os valores de p ajustados são 0,350 e 0,172. A mistura de campanhas e a diferença nos limites dos quintis impedem identificar um efeito instrumental único.

[Quintis e áreas](../saidas/c3/populacao/quintis.csv) · [Distribuições por quintil](../saidas/c3/populacao/distribuicoes.csv) · [KS, médias e erros](../saidas/c3/populacao/ks_medias.csv) · [Figura por região](../saidas/c3/figuras/populacao.png)

### 2.3 Quanto da tendência acompanha a composição

Separei as galáxias pela mediana global m_z = 18,793865. Se ρ é a densidade total, B a densidade com m_z abaixo desse corte e b = B/ρ a fração brilhante, então Δ ln ρ = Δ ln B − Δ ln b. Uso −Δ ln b para medir a mudança de composição em relação à população brilhante. A tabela multiplica os logaritmos naturais por 100. A última coluna mede a diferença em pontos percentuais (pp) da fração com m_z acima ou igual ao corte.

| Mapa no Sul | 100 Δ ln ρ | 100 Δ ln B | −100 Δ ln b | Δ fração fraca (pp) |
|---|---:|---:|---:|---:|
| Profundidade z | +1,43 ± 1,11 | +1,39 | +0,05 ± 0,48 | +0,03 ± 0,25 |
| PSF z | +1,17 ± 1,09 | +0,49 | +0,68 ± 0,50 | +0,35 ± 0,26 |
| E(B−V) | +4,34 ± 1,22 | +3,88 | +0,46 ± 0,52 | +0,24 ± 0,27 |
| PSF g | −2,33 ± 0,96 | −0,71 | −1,62 ± 0,43 | −0,83 ± 0,22 |
| P10 de seeing r | +10,12 ± 1,16 | +13,31 | −3,19 ± 0,46 | −1,63 ± 0,24 |
| P10 de seeing z | +10,22 ± 1,33 | +13,02 | −2,80 ± 0,46 | −1,43 ± 0,23 |

Para o P10 de seeing z, a densidade sobe de 77,95 para 86,34 por deg². Das 8,39 ± 1,08 galáxias adicionais por deg², 2,93 ± 0,50 são da parte mais fraca, cerca de 35% do acréscimo. Como a população brilhante cresce mais depressa, a fração fraca cai de 49,62% para 48,19%. O termo de composição compensa o equivalente a 27% do aumento logarítmico líquido. Ao deslocar o corte para os percentis 35 e 65 de m_z, esse termo passa de −2,80 para −3,71 e −2,46. A diferença na fração fraca é maior em DES (−3,06 ± 0,36 pp) que em DECaLS (−0,75 ± 0,30 pp).

**O que os pesos conseguem corrigir.** Um peso escalar por pixel preserva a fração dentro do pixel. No agregado ele altera o peso relativo entre pixels. Recalculei as frações, a densidade e a projeção da seção 2.4 com os pesos fora do treino da seção 1, fixos durante o jackknife. Nos extremos do P10 de seeing z obtive os seguintes contrastes.

| Peso no Sul | 100 Δ ln ρ | Δ fração fraca (pp) | Δ C₁₀₀ local via n(z) (%) |
|---|---:|---:|---:|
| Sem peso | +10,22 ± 1,33 | −1,43 ± 0,23 | −0,49 ± 0,21 |
| GAM 16 | +12,00 ± 1,34 | −1,45 ± 0,23 | −0,49 ± 0,21 |
| GAM 46 | +0,03 ± 1,35 | −1,43 ± 0,23 | −0,48 ± 0,22 |
| Boosting 16 | +11,95 ± 1,31 | −1,44 ± 0,23 | −0,49 ± 0,21 |
| Boosting 46 | +0,43 ± 1,02 | −1,44 ± 0,23 | −0,49 ± 0,21 |

A mudança de composição persiste mesmo quando a tendência total fica compatível com zero. A decomposição é uma identidade contábil. A fração **causada** por seleção diferencial permanece indeterminada porque o subconjunto brilhante também responde à seleção, à estrutura real e ao viés de galáxias. Para medir a parcela causal seria preciso observar uma população de referência completa ou injetar objetos com propriedades conhecidas e repetir a seleção.

[Decomposição por região](../saidas/c3/populacao/densidade.csv) · [Cortes de brilho e pesos](../saidas/c3/populacao/sensibilidade.csv) · [Projeção com pesos](../saidas/c3/populacao/impacto_pesos.csv) · [Figura dos pesos](../saidas/c3/figuras/pesos_composicao.png)

### 2.4 Impacto aproximado em Cℓ pela mudança de n(z)

**Calibração.** Usei Z_SPEC entre 0 e 1,48, excluindo objetos marcados como TRAINING. Restam 153.182 espectros no Sul, dos quais 136.677 em DECaLS e 16.505 em DES. Dividi o photo-z em 12 intervalos com cortes internos igualmente espaçados entre 0,400 e 0,545 e subdividi cada intervalo pelos tercis regionais de σ_photoz. A menor das 36 células tem 483 espectros no Sul e 65 no ajuste restrito a DES. Também refiz o cálculo usando apenas as 12 células de photo-z.

Em cada célula suavizei o histograma espectroscópico com uma gaussiana de largura 0,7 bin de Δz = 0,02 e somei 0,01 por bin. Ajustei proporcionalmente linhas e colunas até reproduzir a fração fotométrica de cada célula e a distribuição de referência do arquivo [Iron v0.4](../dados/lrg_xcorr/redshift_dist/main_lrg_pz_dndz_iron_v0.4_dz_0.02.txt). Usei bin_1_south para o Sul e para cada uma de suas regiões separadamente, bin_1_north no Norte e bin_1_combined no conjunto. Em cada quintil combinei as distribuições condicionais pelas frequências locais das células. Portanto, os contrastes regionais só medem mudanças internas.

Esta aproximação supõe que a distribuição verdadeira dentro de cada célula se mantenha ao variar as condições de imagem. A seleção dos espectros históricos pode violar essa hipótese. Fixar a distribuição marginal controla a média do catálogo, mas não valida a calibração local. A amostra de calibração descrita por [Zhou et al., seções 2 e 3](https://arxiv.org/pdf/2309.06443#page=6) usa espectroscopia DESI dedicada e do levantamento. Trato aqui Z_SPEC como um indicador auxiliar. Os erros por blocos mantêm fixas as distribuições condicionais e a cosmologia.

**Projeção.** Usei Limber, potência linear de matéria do CAMB com PLANCK18 de `src.mocks`, viés constante comum e somente o termo de densidade. Para massas normalizadas pᵢ em bins iguais, comparei Cℓ proporcionais a Σᵢ pᵢ² H(zᵢ) P((ℓ+½)/χᵢ,zᵢ)/(c χᵢ²). A largura comum dos bins e o viés cancelam nas razões. A tabela mostra 100 × (Cℓ de Q5 / Cℓ de Q1 − 1) no Sul sem pesos. As primeiras três colunas numéricas incluem σ_photoz. A última coluna usa apenas photo-z.

| Mapa | ℓ = 50 (%) | ℓ = 100 ± EP (%) | ℓ = 200 (%) | ℓ = 100 só photo-z (%) |
|---|---:|---:|---:|---:|
| Profundidade g | +0,64 | +0,71 ± 0,22 | +0,70 | +0,33 |
| Profundidade r | +0,48 | +0,57 ± 0,22 | +0,59 | +0,11 |
| Profundidade z | +0,26 | +0,33 ± 0,21 | +0,35 | −0,02 |
| PSF g | −0,43 | −0,45 ± 0,20 | −0,44 | −0,19 |
| PSF r | +0,03 | −0,03 ± 0,21 | −0,04 | −0,07 |
| PSF z | −0,24 | −0,48 ± 0,22 | −0,59 | −0,33 |
| E(B−V) | −0,45 | −0,47 ± 0,23 | −0,47 | +0,01 |
| P10 de seeing r | +0,27 | +0,10 ± 0,20 | +0,01 | −0,17 |
| P10 de seeing z | −0,21 | −0,49 ± 0,21 | −0,60 | −0,54 |

Para o P10 de seeing z, a mudança estimada no redshift verdadeiro médio é −0,00145 ± 0,00033. O contraste de C₁₀₀ é parecido nas duas calibrações do Sul, mas cai para −0,09 ± 0,23% em DECaLS e −0,10 ± 0,35% em DES, com σ_photoz. Em profundidade e E(B−V) a escolha de incluir a dispersão modifica substancialmente a previsão. Portanto, a escala de décimos de ponto percentual é indicativa e depende da calibração e da área.

**Do contraste local ao espectro global.** Para densidades igualadas e regiões grandes em relação à escala angular, estimei também a média dos cinco espectros locais, ponderada pela fração de área, dividida pelo espectro da distribuição média de área, menos um. O termo de primeira ordem cancela e o quadrático é não negativo. Para P10 de seeing z, em ℓ = 100, esse excesso é **+0,0131 ± 0,0046%** no Sul com σ_photoz e +0,0079% só com photo-z. O estimador quadrático inclui dispersão amostral e pode superestimar o efeito. Os mapas são correlacionados e esses excessos não devem ser somados.

Essas razões não medem o viés no pseudo-Cℓ da máscara real ou na amplitude A. Faltam as fronteiras entre regiões, acoplamentos espaciais, mudanças de viés das galáxias, magnificação e efeitos de velocidades. A aproximação de regiões grandes é particularmente frágil para quintis fragmentados. Para avançar com L, priorizaria validar n(z) e o viés por campanha e faixa de brilho com uma amostra espectroscópica independente. A condição de densidade plana, sozinha, deixa passar as mudanças observadas na seção 2.3.

[Distribuições calibradas](../saidas/c3/populacao/nz.csv) · [Projeções e erros](../saidas/c3/populacao/impacto.csv) · [Figura de n(z) e C₁₀₀](../saidas/c3/figuras/impacto.png) · [Amostras e arquivos usados](../saidas/c3/populacao/meta.json)

## 3. Reprodução e verificações

Na raiz do projeto, com os resumos DECam, os mocks do bin 1, os três FITS do catálogo Main e a tabela de redshift disponíveis, execute em ordem. O leitor prefere arquivos completos em `dados/lrg_xcorr/catalogs/` e aceita cópias pelo nome de arquivo em `saidas/c3/cache/`. Os scripts configuram o cache local e uma thread numérica por processo.

```bash
.venv/bin/python -B scripts/c3_exposicoes.py --processos 3 --quantidade 10 --refazer
.venv/bin/python -B scripts/c3_gam.py
.venv/bin/python -B scripts/c3_resumo.py
.venv/bin/python -B scripts/c3_ablacao.py
.venv/bin/python -B scripts/c3_populacao.py
.venv/bin/python -B scripts/c3_figuras_populacao.py
.venv/bin/python -B scripts/c3_sensibilidade.py
.venv/bin/python -B scripts/c3_testes.py
```

Em `saidas/c3/exposicoes/`, os arquivos chi, cls e ganho com sufixo −1 contêm os dados reais, os de 0 a 9 contêm os nulos e os de sufixo gam reúnem os céus do modelo aditivo. Sem `--refazer`, o primeiro script reaproveita realizações já concluídas. Os arquivos F em `saidas/c3/` guardam a resposta prevista. O peso aplicado é seu inverso. Os CSVs de potência e impacto armazenam razões fracionárias antes da conversão para porcentagem.

Os [sete testes](../saidas/c3/testes.log) passaram. Conferi visitas em 150 pixels, separação das dobras e regiões, equivalência com os estimadores de referência, independência entre colunas do GAM, contagens e decomposição, margens de n(z) e recuperação dos resultados sem pesos com pesos unitários. Todas as saídas desta rodada estão em `saidas/c3/`. As pastas dos lotes do Colab ficaram intactas.
