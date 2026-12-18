# Codex 2, rodada 6 (C12) · Cobertura, excesso angular e resposta não linear de f_NL

Retomei a configuração principal da [rodada 9](RELATORIO-CODEX-9.md). São as LRGs Main DR9, NSIDE 32, 18 mapas projetados com coeficientes próprios por bin e uma amplitude A comum perfilada. Usei os sete intervalos de ℓ entre 2 e 63, os quatro autos e seis cruzados na análise conjunta e o termo de população marginalizado de C6. Mantive o gerador e a hipótese de viés fixo de C9. As conclusões valem para essa construção. O [plano](../saidas/c12/plano.json) separa a calibração da validação.

**Decisão da rodada.** A cobertura conjunta no nulo chega a 67,2% nos 320 céus independentes. O excesso em ℓ 2–4 depende das projeções de seeing e da região, e persiste após os cortes. Não há base para convertê-lo em uma medida cosmológica de f_NL. Os três pares de C10 têm custo pequeno, mas deixam quase todo o viés de C9. A base mista reduz o efeito das três injeções e exige nova validação.

## 1. Cobertura no nulo

### 1.1 Controles independentes

Antes de usar contagens contaminadas, reproduzi o perfil gaussiano original. Nos mesmos 100 limpos de teste de C9 em f_NL = 0, a cobertura foi 47% no bin 1 e 51% nos quatro. A maior diferença absoluta nas curvas de −2 ln L foi inferior a 7 × 10⁻¹².

Gerei 800 novos céus lognormais correlacionados em f_NL = 0. O campo do primeiro bin na semente 29.000 foi comparado ao nativo de C1 antes de gerar os limpos. As intensidades são somadas de 256 para 64 antes de sortear Poisson. Usei as seguintes partições.

| Sementes | N | Uso |
|---|---:|---|
| 39.000–39.255 | 256 | Médias das três injeções de C9 e covariâncias de referência |
| 120.000–120.255 | 256 | Ampliação da covariância no nulo para 512 céus |
| 120.256–120.479 | 224 | Calibração do corte da razão de verossimilhanças |
| 120.480–120.799 | 320 | Validação independente da cobertura |
| 29.000–29.099 | 100 | Reprodução da referência anterior, sem entrar nos novos cortes |

Mantive a mesma média de 256 céus para variar só a estimação de covariância. Comparei 64, 128, 256 e 512 céus em subconjuntos aninhados. A covariância móvel de C9 interpola as matrizes estimadas em −25, 0 e +25 e inclui o logaritmo do determinante. A fixa usa a matriz em zero para toda a grade. Ambas preservam correlações dentro de cada banda e 20% da covariância entre bandas. Testei também 100% com 512 céus.

Para tratar a assimetria, transformei os autos em 2–4 e 5–7 pela raiz cúbica da potência incluindo o ruído projetado. Reescalei a transformação para que valor e derivada no pivô da média limpa em zero coincidam com os da identidade. Reestimei médias e covariâncias transformadas nas simulações e linearizei a resposta a A em torno de 1. Mantive os cruzados com sinal e as demais bandas na escala original. É uma gaussiana em variáveis transformadas. Para separar o efeito das maiores escalas, repeti os ajustes a partir de ℓ = 8.

O escore de cobertura é a diferença entre −2 ln L no valor verdadeiro, após perfilar A, e o mínimo global. O limite nominal é 1. O limite empírico é o 153º escore em ordem crescente nos 224 céus de calibração, posto dado pelo teto de 0,68 × 225. O estimador pontual continua o mesmo. Esse procedimento calibra a inclusão de zero, sem garantir cobertura em outros f_NL.

### 1.2 Resultado nos 320 céus reservados

![Cobertura nominal e calibrada na reserva. A linha vertical marca 68%.](../saidas/c12/figuras/cobertura.png)

| Método | Cobertura nominal bin 1 | Quatro bins | σ bin 1 | σ conjunta |
|---|---:|---:|---:|---:|
| Móvel, 64 | 52,2% | 33,4% | 22,01 | 5,54 |
| Móvel, 128 | 53,1% | 52,8% | 21,83 | 4,84 |
| Móvel, 256 (C9) | 53,1% | 59,1% | 21,81 | 4,72 |
| Móvel, 256, raiz cúbica | 60,9% | 58,8% | 21,81 | 5,09 |
| Fixa, 64 | 62,2% | 51,9% | 22,03 | 4,57 |
| Fixa, 128 | 63,8% | 63,1% | 22,05 | 4,41 |
| Fixa, 256 | 64,4% | 65,6% | 21,93 | 4,46 |
| **Fixa, 512** | **62,5%** | **66,6%** | **21,90** | **4,36** |
| Fixa, 512, raiz cúbica | 62,2% | 66,6% | 21,33 | 5,08 |
| Fixa, 512, correlações integrais | 65,3% | 64,4% | 23,75 | 5,13 |
| Fixa, 512, ℓ ≥ 8 | 66,6% | 63,8% | 47,29 | 10,11 |

σ é a dispersão amostral do melhor ajuste. O 47–51% original tem flutuação amostral de cerca de 5 pontos percentuais por 100 céus. A subcobertura reaparece em grau menor no lote independente. Três comparações esclarecem a origem.

* **Dependência em f_NL.** Mantendo os mesmos 256 céus e fixando a matriz, a cobertura aumenta 11,3 ± 2,5 pontos no bin 1 e 6,6 ± 2,7 no conjunto. São erros padrão de diferenças pareadas entre indicadores de cobertura. É o ganho mais consistente. A ablação engloba tanto a mudança das matrizes quanto a do determinante e o ruído de sua interpolação.
* **Assimetria.** A raiz reduz a assimetria do primeiro auto de 0,79 para 0,20 e a do quarto de 1,25 para 0,28 em ℓ 2–4. Com a matriz móvel, recupera 7,8 ± 2,1 pontos no primeiro bin e −0,3 ± 2,1 no conjunto. Com a fixa de 512, a diferença conjunta é 0,0 ± 1,8 pontos e σ cresce 16%. Excluir as bandas inferiores mais que dobra a dispersão.
* **Tamanho do lote.** As 70 componentes conjuntas são sensíveis à estimação com 64 céus, mesmo com regularização. Passar de 256 a 512 na fixa muda a cobertura em −1,9 ± 0,8 e +0,9 ± 1,2 pontos. A precisão adicional por si só explica pouco da falha original. Esses erros condicionam no lote de calibração específico.

**Corte calibrado.** Na fixa de 512, os limites 1,151 e 1,041 dão 65,9% e 67,2% na reserva (erro binomial ≈ 2,6 pontos, além da incerteza do limiar). Até o perfil C9 atinge 68,8% em ambos com limites próprios de 1,732 e 1,599. O viés médio da fixa permanece em −4,20 ± 1,22 e −0,79 ± 0,24, respectivamente −0,19 e −0,18 σ. Portanto a calibração é útil no nulo e não corrige o viés pontual. Nas tarefas seguintes mantive a escolha prévia de matriz fixa para inferência conjunta.

Arquivos de auditoria incluem [cobertura](../saidas/c12/cobertura.csv), [contrastes](../saidas/c12/contrastes.csv), [assimetria](../saidas/c12/assimetria.csv) e [perfis por semente](../saidas/c12/perfis_limpos.csv).

Como controle, o ajuste só com os quatro autos deu 66,6% na móvel de 256 e 70,9% na fixa de 512, com σ de 4,75 e 4,51. Os cruzados contribuem para a sensibilidade da cobertura à modelagem da covariância.

## 2. Origem do excesso no auto do primeiro bin

### 2.1 Comparação com os limpos

Apliquei o mesmo operador aos dados e a cada mock. Em NSIDE 64, cada pixel pertence à campanha de maior área entre seus filhos de 256. A latitude galáctica vem do centro em 64. A máscara restrita exclui a união dos decis superiores de área em EBV (> 0,07846) e densidade estelar (> 1.581,09), definidos no levantamento inteiro. Restam 83,4% da área. Somei as contagens em 32, retirei o monopolo e projetei os mapas por área, com novo traço de ruído em cada recorte. Reproduzi as potências reais das duas bandas de C9 com erro relativo menor que 10⁻⁹.

Uso z = (potência observada − média limpa) / desvio padrão limpo, com 256 céus em cada hipótese. A comparação regional fixa A = 1 para evitar ajustar a amplitude de um recorte usando o próprio excesso. Por isso z no total difere um pouco dos +7,72 e +3,76 de C9 com A perfilado. A potência em 2–4 foi 22,84 × 10⁻⁵ ante 3,61 no nulo e 5,37 em +25, nas mesmas unidades. Em 5–7 foi 13,88 contra 6,59 em +25.

| Recorte | Área base (graus²) | z em 2–4 | z em 5–7 | z restrita em 2–4 | z restrita em 5–7 |
|---|---:|---:|---:|---:|---:|
| Total | 17.215 | 7,77 | 3,83 | 7,48 | 2,50 |
| Norte (BASS/MzLS) | 4.396 | −0,19 | −0,76 | −0,59 | −0,95 |
| DECaLS | 8.122 | 3,77 | 3,34 | 1,89 | 2,98 |
| DES | 4.697 | 9,74 | 3,39 | 11,08 | 4,00 |
| Galáctico norte | 9.409 | 1,44 | 2,08 | 0,72 | 1,43 |
| Galáctico sul | 7.806 | 6,13 | 3,12 | 6,38 | 3,37 |

A tabela usa f_NL = +25, o extremo calibrado que C9 preferiu, e refaz os 18 coeficientes em cada recorte. Calculei o máximo unilateral de z nos 24 testes (seis recortes × duas bandas × duas máscaras) em cada céu independente. Nenhum dos 100 máximos de +25 alcançou o z do total em 2–4, nem o do DES ou do sul galáctico nessa banda. O posto com correção de uma unidade dá 1/101. Em 5–7 o total dá 4/101 e, após a máscara, 22/101. No nulo os resíduos totais são 13,14 e 5,38. São testes exploratórios após observar C9. As bandas são assimétricas e os recortes se sobrepõem. Não se podem converter esses z em significâncias gaussianas nem somá-los.

![Comparação das projeções de 16 e 18 mapas por recorte no bin 1.](../saidas/c12/figuras/regioes.png)

### 2.2 O que muda quando se troca a base

* Ajustar globalmente antes de recortar dá z de 10,02 no norte em 2–4. Ao ajustar no próprio norte, cai para −0,19. No DES o valor vai de 5,71 a 9,74. Recombinando os três ajustes locais na janela total antes de medir, z fica em 4,28 e 2,56. A primeira banda perde 13,24 × 10⁻⁵ ante queda esperada de 2,12 × 10⁻⁵ em +25. A projeção global transfere estrutura entre regiões.
* Cruzei o resíduo com os 18 mapas e outros 31, incluindo estatísticas das exposições de C3, densidade estelar suavizada a 1° e frações regionais. Em 2–4 no DES, o P10 do seeing r tem z cruzado de −8,76 e o P50 r, fora da base, −8,45. Ambos atingem o piso de 1/101 mesmo comparando com o máximo absoluto da busca em mapas, recortes, bandas e máscaras, inclusive cortes isolados. A ortogonalidade no ajuste em pixels não exige ortogonalidade em uma banda. O cosseno entre os vetores harmônicos vale −0,695 e −0,680. Após normalizar pela amplitude e repetir a busca, os postos são 97/101 e 98/101 e o menor valor de toda a busca é 17/101. Há excesso na amplitude cruzada, sem identificação inequívoca de um mapa pela direção do sinal.
* No total, os 46 mapas de imagem deixam z de 7,67 e 2,21. Acrescentar o halo e os contrastes regionais leva a 7,05 e 1,79. Com a máscara restrita e 49 mapas ainda restam 7,20 e 1,13. Cortar somente EBV com os 18 originais dá 7,56 e 3,70. Cortar somente estrelas dá 8,20 e 2,63. A banda 5–7 é a mais sensível ao acréscimo de mapas e ao corte estelar.

### 2.3 Diagnóstico adicional dos dois P10

No DES, a troca de 16 por 18 muda z em 2–4 de 1,11 para 9,74. Acrescentar só o P10 r leva a 8,20 e só o P10 z a 9,03. A potência sobe de 3,98 para 14,18 × 10⁻⁵. Escrevendo os harmônicos como a₁₈ = a₁₆ + d, a potência de d acrescenta 6,74, o cruzado com a₁₆ acrescenta 3,44 e a correção do ruído 0,02, nas mesmas unidades. Nos limpos de +25 a diferença esperada é −0,52 e nenhum dos 100 testes mostra aumento igual ao observado. A projeção reduz a norma em pixels, mas pode elevar potência em uma banda.

O indicador de cobertura das exposições de C3, introduzido após ver o contraste, reduz o z total de 7,77 para 4,49. Em pixels totalmente cobertos (73,3% da área) fica em 4,03. No DES, 99,8% da área é totalmente coberta e o z ainda é 9,73. Assim, há um efeito de janela no total e uma dependência forte dos modos de seeing dentro do DES.

**Veredito.** É possível localizar uma contribuição da própria projeção e da variação regional. A causa física completa continua em aberto. Nem o total com 16 mapas (z = 5,88) nem o de 18 se comporta como os céus limpos no nulo ou no extremo +25. A preferência de C9 por +25 não explica o padrão. A hipótese de f_NL fora da faixa simulada não foi testada. Suspenderia a interpretação cosmológica dos 18 e manteria 16, 18, janela e ajustes por campanha como controles em nova validação independente.

Resultados em [recortes](../saidas/c12/excesso.csv), [contrastes pareados](../saidas/c12/quedas.csv), [cruzados e cossenos](../saidas/c12/alinhamentos.csv), [mapas e cortes](../saidas/c12/mapas.json) e [decomposição do seeing](../saidas/c12/seeing.csv). Nas tabelas, l = 2 e 5 indica o início da banda e 27 designa a união 2–7.

## 3. Respostas por bin e custo da projeção não linear

### 3.1 O que foi injetado e como foi medido

Usei três experimentos pareados. Para os dois novos, regenerei os campos da reserva em NSIDE 256, conferi a taxa limpa de cada pixel de 64 e apliquei desbaste e superposição de Poisson com as intensidades calculadas em 256. Isso preserva a variação da seleção dentro do pixel. Cada bin tem seu próprio sorteio.

1. **Original C9.** Mantive os 100 céus de teste em cada um dos três valores 0, +25 e −25. A lei é compartilhada pelos bins. Escrevendo D, Z, E para GALDEPTH_Z, PSFSIZE_Z e EBV padronizados por área e truncados em ±4, defino H = ln[0,85 + 0,15 sigmoid(3(D + 0,5))] e W = 0,025 ZD. O logaritmo da resposta antes de normalizar é H − 0,04 E + W.
2. **Distinta.** Nos 320 novos céus em zero, usei a × [a H − 0,04 E + (2 − a) W], com a = 0,7, 0,9, 1,1 e 1,3, respectivamente. Depois de normalizar F para média unitária em área, a raiz da média de (F − 1)² é 3,98%, 5,61%, 7,65% e 10,13%. As amplitudes são sintéticas.
3. **Interação de controle.** Na mesma reserva injetei produtos de tangentes hiperbólicas centradas, com amplitude RMS de 5%, entre EBV e PSFSIZE g, r, z e z, respectivamente. Os deslocamentos são combinações de ±0,45 com inclinação 2. É um controle da classe identificada em [C10, seção 4](RELATORIO-CODEX-10.md), sem repetir suas funções aleatórias ou treinar o detector nos dados reais.

Escolhi externamente os três pares EBV × PSFSIZE g, r, z. A injeção de C9 contém outro par, profundidade z × PSFSIZE z. Separei o teste pré-especificado desses três pares dos controles informados pela lei. Calculei produtos e quadrados em 256 a partir de mapas padronizados sem truncamento e tirei médias por área em 32. Ortonormalizei a base centrada por QR ponderado. Projetei no mapa e propaguei pelo modelo as médias das três injeções, o traço de ruído, a covariância, a janela de população e o corte limpo de cada configuração. Ajustei coeficientes próprios nos quatro bins e repeti três bases sob a restrição de coeficientes comuns. Comparo σ em limpos independentes por reamostragem pareada das 320 sementes, com 4.000 réplicas.

### 3.2 Comparações no nulo

O perfil móvel original reproduz a média +17,17 sob a família C9, com média limpa −2,14 e deslocamento pareado +19,31 ± 0,59. Passando à fixa de 512, o limpo desses 100 céus dá −0,98 e o contaminado +11,37. O deslocamento ainda é +12,34 ± 0,40. A cobertura calibrada cai a 4%. A troca de verossimilhança sozinha deixa viés de seleção substancial.

Na tabela, Δ é a média de f̂ contaminado menos f̂ limpo no mesmo céu. As três colunas são experimentos separados. Calculei σ nos 320 limpos da reserva. O intervalo de 95% do custo é condicional às mesmas médias, matriz e geometria.

| Base além dos 18 | Δ original | Δ distinta | Δ interação | σ | Custo relativo [95%] |
|---|---:|---:|---:|---:|---:|
| Nenhuma | 12,34 | 18,36 | 32,61 | 4,36 | referência |
| 3 pares C10 | 11,60 | 17,69 | 16,05 | 4,41 | +1,2% [−1,0, +3,5] |
| Pares e 4 quadrados envolvidos | 9,42 | 15,29 | 15,79 | 4,54 | +4,0% [+0,7, +7,2] |
| 16 quadrados | 1,23 | 3,29 | 31,36 | 4,82 | +10,4% [+4,1, +17,3] |
| Profundidade z e PSF z (D², DZ, Z²) | 1,61 | 3,93 | 32,82 | 4,40 | +0,9% [−0,9, +2,8] |
| Pares C10 e profundidade | 1,40 | 3,66 | 16,53 | 4,50 | +3,1% [+0,1, +6,1] |
| 16 quadrados e 4 pares | 1,18 | 3,45 | 15,24 | 5,02 | +15,1% [+8,1, +23,0] |
| Termos conhecidos H, W, E truncado | −0,16 | 0,42 | 32,83 | 4,38 | +0,5% [−1,5, +2,8] |
| 12 produtos tanh de C10 | 12,51 | 18,83 | −0,01 | 4,58 | +5,0% [+1,1, +9,1] |
| Mista, exploratória | 0,34 | 1,11 | 0,05 | 4,66 | +6,9% [+2,5, +11,6] |

![Deslocamentos e custo de cada base. As barras de Δ usam 1,96 erro padrão e as de custo usam percentis 2,5 e 97,5.](../saidas/c12/figuras/naolinear.png)

Os três pares custam apenas 0,053 em σ, mas deixam Δ = +11,60 ± 0,38 na original e +17,69 ± 0,24 na distinta. Mesmo na interação, acertar os nomes dos mapas só reduz o deslocamento pela metade. Usar os 12 produtos tanh que abrangem exatamente as funções do controle dá Δ = −0,005 ± 0,036 e 67,5% de cobertura. Os termos H, W e E da própria lei de profundidade dão Δ = +0,42 ± 0,06 na distinta e 67,8% de cobertura. Esses controles incorporam conhecimento do gerador.

**Respostas distintas.** Impor coeficientes comuns reduz σ de 4,36 para 3,64, mas o deslocamento sob a variante distinta sobe de +18,36 ± 0,24 para +40,71 ± 0,89. Mesmo com os 20 termos quadráticos adicionais, impor coeficientes comuns deixa +30,81 ante +3,45 para coeficientes independentes. A tabela mostra o deslocamento ajustando um auto por vez nessa variante. Os quatro ajustes usam amplitudes próprias quando isolados e não se somam para formar o conjunto.

| Base | Bin 1 | Bin 2 | Bin 3 | Bin 4 |
|---|---:|---:|---:|---:|
| 18 | 9,97 | 17,22 | 20,63 | 27,46 |
| 18 + pares C10 | 9,53 | 16,69 | 19,54 | 26,60 |
| 18 + profundidade | 0,24 | 0,75 | 3,59 | 7,29 |
| 18 + 20 quadráticos | 0,05 | 0,67 | 2,85 | 6,59 |
| 18 + H, W, E truncado | −0,14 | −0,38 | 0,55 | 0,79 |
| 18 + expansão mista | 0,34 | 0,93 | 1,17 | 1,46 |

Os três termos de profundidade são o controle quadrático mais econômico para a família original. O resultado conjunto em zero tem média +0,64, σ = 4,74 e 66% de cobertura calibrada nesse cenário. A variante distinta ainda dá média +3,19 (0,71 σ), Δ = +3,93 ± 0,14 e cobertura 52,2%. Os bins 3 e 4 respondem pela maior parte do problema remanescente.

**Limite fora do nulo.** Na família original com os três termos de profundidade, as médias são −23,54 e +25,04 para −25 e +25. A cobertura nominal é 69% e 20%, respectivamente. Já nos limpos correspondentes é 76% e 21%. A matriz fixada em zero não serve de calibração universal. Não transferi o corte empírico aos extremos. Os perfis ainda permitem extrapolação até ±120 como em C9. Alguns ajustes individuais saturam, sobretudo na interação de 5% do primeiro bin. A coluna borda registra essas ocorrências.

### 3.3 Base mista de desenvolvimento

Após inspecionar as ablações, combinei os 18 mapas, os três termos de profundidade, duas funções tanh[2(d ± 0,45)] da profundidade z padronizada sem truncamento d e os 12 produtos tanh de C10. São 35 modos por bin, além da média. Essa escolha reutiliza a reserva para desenvolvimento. Não constitui validação independente da nova base.

* O custo é +0,30 em σ, ou +6,9%. Os deslocamentos são +0,34 ± 0,13 na original, +1,11 ± 0,08 na distinta e +0,05 ± 0,03 na interação.
* As coberturas calibradas em zero são 64,1% no limpo novo, 61,0% na original de C9, 63,1% na distinta e 66,6% na interação. A média de +0,18 na distinta combina −0,94 do limpo com +1,11 da seleção. A proximidade de zero encobre cancelamento. O viés no próprio limpo é −0,201 σ e a cobertura nominal na original em +25 é 27%.
* **Decisão.** Levar a base mista e o controle de três termos de profundidade a novos céus independentes. Recalibrar o perfil em vários valores de f_NL antes de inverter testes para obter uma região de confiança. A rodada não reabriu os dados para escolher um novo valor de f_NL e não substitui as 21 células de aprovação de C9.

Arquivos da tarefa incluem [amplitudes injetadas](../saidas/c12/injecoes.csv), [resultados por bin e família](../saidas/c12/naolinear.csv), [custos e intervalos](../saidas/c12/custos.csv) e [ajustes individuais](../saidas/c12/ajustes.csv.gz). A coluna bin = 0 indica o conjunto. Os arquivos espectros_*.npz guardam as bandas já corrigidas pelo ruído para cada projeção.

## 4. Reprodução e verificações

Executei tudo localmente com no máximo quatro processos de cálculo de uma thread. Não houve necessidade do Colab. Usei o ambiente do projeto na raiz, os insumos locais de C3 e C6 e os mocks, teorias, mapas e bandas v2 de C9. O [plano inicial](../src/fnl/plano12.json) cobre as escolhas principais. A decomposição do seeing, os controles com conhecimento da lei e a base mista são diagnósticos adicionais.

```bash
mkdir -p saidas/c12/cache
export TMPDIR="$PWD/saidas/c12/cache" MPLCONFIGDIR="$PWD/saidas/c12/cache"
export XDG_CACHE_HOME="$PWD/saidas/c12/cache" PYTHONPATH="$PWD" MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
.venv/bin/python -B scripts/c12_lote.py --somente-lote --jobs 3
.venv/bin/python -B scripts/c12_cobertura.py
.venv/bin/python -B scripts/c12_territorios.py
.venv/bin/python -B scripts/c12_seeing.py
.venv/bin/python -B scripts/c12_injetar.py
.venv/bin/python -B scripts/c12_bandas.py
.venv/bin/python -B scripts/c12_naolinear.py
.venv/bin/python -B scripts/c12_figuras.py
.venv/bin/python -B scripts/c12_testes.py
```

Os geradores retomam por semente. O script de bandas aceita `--retomar` para reutilizar grupos completos com as mesmas chaves. Use a execução integral ao mudar uma base. Os controles em [c12_testes.py](../scripts/c12_testes.py) passaram, incluindo partições disjuntas, reprodução dos perfis de C9, potências de 2–7 por dois operadores, conservação da área, projeções comum e independente, e consistência entre as tarefas 1 e 3. Veja o [registro da auditoria](../saidas/c12/testes.log).
