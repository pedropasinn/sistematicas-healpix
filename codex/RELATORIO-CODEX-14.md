# Codex 2, rodada 7 · Validação independente e inversão de testes

**Conclusão.** A inversão passou nos seis pontos limpos, com cobertura de 57,8% a 74,2% para a mista. A seleção inédita deixou viés de +26,11 em zero e cobertura nula. Os ajustes regionais reduziram esse viés para +11,67, com maior dispersão nos limpos. Os cenários de seeing permitem aumento de potência no DES, mas nenhum reproduziu a amplitude do cruzado observado. **Não há medida cosmológica aprovada de f_NL nesta rodada.**

## Protocolo congelado

Antes de simular, salvei o [plano](../src/fnl/plano14.json) e as [assinaturas](../saidas/c14/congelado.sha256) dos componentes herdados de C12. A candidata é a base mista global de 35 modos por bin. Os comparadores são 16, 18, 18 com os três termos de profundidade, 18 regionais e mista regional. O bruto só retira a média. Os critérios da decisão são simultâneos nas cinco famílias e seis valores de f_NL. Nenhuma troca de candidata com base na validação.

Reservei 160 sementes para cortes e transferência e 128 para validação em cada ponto. Os seis blocos começam em 1.764.000, separados por 1.000, em ordem crescente de f_NL. Os mocks antigos só treinam a média e a covariância. As contagens observadas permanecem fechadas até a decisão.

## 1. Validação da base mista

### 1.1 Desenho

Cada realização começa com quatro campos lognormais correlacionados em NSIDE 256. Mantive as janelas, os vieses e a resposta de [C9](RELATORIO-CODEX-9.md). Para −10, +10 e +50 apliquei a resposta ao espectro de base e refiz a inversão lognormal e a fatoração multivariada, sem extrapolar contagens. Os espectros de −25, 0 e +25 são os originais. A inversão trunca modos gaussianos com potência negativa em −25 (bin 3 em ℓ 3, bin 4 em ℓ 4) e −10 (bin 3 em ℓ 2). O erro máximo em ℓ 2–63 na escala dos picos dos autos é 0,557% e 0,658% nesses dois casos. Nos demais fica abaixo de 0,000052%. Veja o [registro do gerador](../saidas/c14/preparar.log).

Usei apenas a geometria de C9, colunas de imagem, taxas fiduciais reconstruídas pelo ruído de C12 e respostas de seleção pré-existentes. Cada novo f_NL usa sementes próprias. Dentro de cada céu, pareei cada contaminação à contagem limpa pelo desbaste e superposição de Poisson das intensidades calculadas em 256.

* **Limpa** tem resposta unitária. **Original** usa a mesma lei de C9 nos quatro bins, com RMS de 6,58%.
* **Distinta** usa a lei de [C12](RELATORIO-CODEX-12.md) com dependência da profundidade e amplitude diferentes nos quatro bins (RMS de 3,98%, 5,61%, 7,65% e 10,13%). **Interação** reproduz os produtos tanh entre poeira e PSF com RMS de 5%. A base mista já contém essas formas.
* **Inédita** aplica F = 1 + a × padronizar[arctan(1,4 d e)], com d = GALDEPTH_Z e e = EBV padronizados por área e sem truncamento. Usei a = 0,035, 0,045, 0,055 e 0,065. Nenhuma base contém esse produto com essa resposta.

Mantive o ajuste conjunto dos quatro autos e seis cruzados em sete bandas de ℓ 2 a 63. A base de 21 modos acrescenta à de 18 os termos d², dz e z², com z = PSFSIZE_Z padronizado. A mista soma duas transições suaves de profundidade e doze produtos tanh. Cada ajuste regional atribui o pixel de 64 à campanha de maior área em 256. Guardei a contagem separada por campanha dentro de cada pixel de 32. Retirei monopolos e modos locais e só então somei as contribuições harmônicas, preservando os cruzados entre regiões. As projeções regionais retiram 57 e 108 modos incluindo as médias. Todos os ajustes usam coeficientes por bin.

A média quadrática usa os 256 céus de calibração de C9 em cada um dos três pontos antigos. A covariância fixa no nulo usa também os 256 extras de C12, com peso 0,2 nas covariâncias entre bandas. Recalculei as bandas, o ruído e a resposta da projeção em cada base. Mantive o termo de população de C6 no primeiro bin e perfilei A em [0,15, 2,6] na grade de f_NL de −120 a +120 com passo 0,5. O ajuste em +50 testa a extrapolação da média. Nenhum dos 1.728 novos céus estima esses parâmetros.

**Regra de aprovação.** Em cada célula, exigi |viés| / σ < 0,2, cobertura de 55% a 80% inclusive e σ até 1,2 vez a do bruto limpo no mesmo f_NL. σ é o desvio padrão entre as 128 estimativas na célula. O custo relativo de cada projeção usa como referência os 18 globais em limpos e percentis de 4.000 reamostragens pareadas. Os erros amostrais condicionam no treino e nos limites de teste.

### 1.2 Execução e rastreabilidade

O [pacote retomável](../saidas/c14/c14_colab.zip) contém o [LEIA-ME](../saidas/c14/pacote/LEIA-ME.md), o plano, o gerador e os insumos numéricos sem contagens observadas. Cada uma das 12 partes inclui 24 sementes de cada ponto. O Claude devolveu as partes 9, 10 e 11 do Colab, totalizando 432 céus. Reproduzi um céu por f_NL localmente e comparei os 840.708 valores de contagem das cinco famílias e dos dois cenários de seeing. Não houve diferença. A [tabela de reprodução](../saidas/c14/replica.csv) registra os identificadores. As demais partes são locais. Cada arquivo é gravado primeiro em nome temporário e renomeado quando completo.

A nova implementação reproduziu as bandas do treino em 18, 21 e 35 modos de C12, com tolerância absoluta de 10⁻¹⁴ e relativa de 10⁻⁸. O treino usa 6.369 células de campanha e posição, recombinadas em 6.157 pixels. A [tabela de postos](../saidas/c14/postos.json) inclui os monopolos.

### 1.3 Resultado independente

**A mista global falhou na validação.** Passou nos três critérios simultaneamente em 6 das 30 células. Nenhuma alternativa passou nas 30. A tabela mostra o viés em unidades de f_NL quando o valor injetado é zero, a dispersão do limpo e o número de células aprovadas na grade inteira. Nas quatro colunas finais, V conta viés, C cobertura, D dispersão e VCD a interseção.

| Projeção | Limpa | Original | Distinta | Interação | Inédita | σ limpa | V | C | D | VCD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | −0,78 | 11,92 | 18,12 | 32,24 | 50,88 | 5,58 | 6 | 9 | 24 | 4 |
| 18 | −0,91 | 11,66 | 17,29 | 31,91 | 49,06 | 5,63 | 6 | 9 | 22 | 4 |
| 21 | −1,20 | 0,54 | 3,03 | 32,16 | 50,55 | 6,43 | 10 | 15 | 19 | 5 |
| **Mista** | **−0,87** | **−0,68** | **0,24** | **−1,02** | **26,11** | **5,26** | **17** | **25** | **15** | **6** |
| 18 regionais | −0,43 | 5,96 | 7,06 | 22,41 | 19,32 | 7,21 | 4 | 14 | 15 | 0 |
| Mista regional | −0,66 | −0,86 | −0,41 | −0,55 | 11,67 | 7,80 | 17 | 25 | 10 | 4 |

No nulo, a mista reproduz o padrão de C12 nas três famílias conhecidas. O incremento contra o limpo pareado é +0,19 ± 0,27 na original, +1,11 ± 0,13 na distinta e −0,16 ± 0,19 na interação. Na inédita sobe a **+26,97 ± 0,45**. A versão regional reduz esse incremento para +12,33 ± 0,46 e a cobertura continua em apenas 17/128. O benefício depende da lei de seleção. A mista global já falha no viés nos próprios limpos de −10 (−0,250 σ) e +50 (−0,329 σ).

![Viés dividido pelo desvio padrão da célula, por projeção e injeção.](../saidas/c14/figuras/vies.png)

### 1.4 Custo nos limpos

| Método | σ em −25 | −10 | 0 | +10 | +25 | +50 | Custo em 0 ante 18 [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bruto | 5,05 | 4,52 | 4,27 | 4,10 | 10,41 | 23,45 | −24,2% [−30,3, −18,2] |
| 16 | 5,92 | 5,42 | 5,58 | 4,97 | 12,07 | 9,56 | −1,0% [−4,4, +1,5] |
| 18 | 6,00 | 5,92 | 5,63 | 5,17 | 12,16 | 16,14 | referência |
| 21 | 5,91 | 5,77 | 6,43 | 5,35 | 12,02 | 9,54 | +14,2% [−4,7, +57,9] |
| Mista | 6,06 | 6,73 | 5,26 | 5,56 | 7,35 | 9,76 | −6,6% [−29,9, +17,5] |
| 18 regionais | 6,85 | 7,02 | 7,21 | 5,84 | 13,70 | 16,65 | +28,0% [+3,8, +72,0] |
| Mista regional | 7,05 | 8,05 | 7,80 | 6,27 | 8,45 | 9,77 | +38,5% [+3,4, +88,7] |

O aparente ganho da mista em zero é impreciso. O intervalo inclui o custo de +6,9% de C12. O limite de dispersão em zero é 1,2 × 4,27 ≈ 5,12, abaixo dos 5,26 da mista. As caudas afetam o custo. Com 18 mapas há máximos em −93 para +25 injetado e −102,5 para +50. Mantive esses céus e os mínimos globais da grade. O bruto chega à borda em 784 ajustes, nenhum método projetado a atinge.

Arquivos de auditoria incluem [210 células](../saidas/c14/validacao.csv), [critérios](../saidas/c14/criterios.csv), [custos](../saidas/c14/custos.csv), [26.880 ajustes](../saidas/c14/individuais.csv.gz) e o [veredito anterior à abertura](../saidas/c14/veredito.json).

## 2. Inversão de testes em seis pontos

**Nos limpos, sim.** A cobertura ficou entre 55% e 80% em todos os pontos nas sete configurações. A mista também ficou nessa faixa nas três famílias conhecidas. Na inédita, só +50 passou em cobertura e ainda tem viés de +0,671 σ.

Para cada método e hipótese f, calculei a diferença entre −2 ln L com A perfilada nesse ponto e o mínimo global. O limite q(f) é o 110º escore dos 160 limpos de calibração em ordem crescente, dado pelo teto de 0,68 × 161. Retive todos os nós com escore ≤ q(f). A construção é pontual sob a distribuição limpa simulada, com amplitude geradora unitária e as demais hipóteses de C9. Não exige um mesmo limiar nos seis pontos. As colunas de cobertura abaixo usam **outros 128 céus por ponto**.

| f_NL | q da mista | Corte 1 | Corte de zero | Inversão | Aceitos |
|---:|---:|---:|---:|---:|---:|
| −25 | 0,768 | 73,4% | 75,0% | 68,8% | 88 |
| −10 | 0,831 | 62,5% | 65,6% | 61,7% | 79 |
| 0 | 1,064 | 60,2% | 61,7% | 61,7% | 79 |
| +10 | 2,100 | 43,0% | 43,0% | 57,8% | 74 |
| +25 | 10,288 | 27,3% | 28,1% | 74,2% | 95 |
| +50 | 46,326 | 8,6% | 10,2% | 71,9% | 92 |

![Cobertura da base mista nos limpos e nas quatro injeções de seleção.](../saidas/c14/figuras/inversao.png)

Os cortes crescem muito em +25 e +50. A covariância fixa no nulo subestima a dispersão do escore nesses pontos. A inversão corrige a frequência de inclusão no modelo limpo, sem corrigir a estimativa pontual. O erro binomial em torno de 68% é 4,1 pontos percentuais para 128 testes, além da flutuação do limite treinado em 160. O resultado dentro da faixa é uma verificação empírica.

Para visualizar a região entre os nós, interpolei q linearmente, sem estender o suporte além de [−25, +50]. Mantive todos os componentes da região de aceitação. Os perfis continuam minimizados na grade ampla. Em 120 dos 768 testes limpos da mista não há nó aceito e em 33 a região interpolada também é vazia, concentrados nas extremidades. A cobertura entre nós não foi validada. Os [42 limites](../saidas/c14/limites.csv) e os indicadores por nó permitem reconstruir a decisão discreta.

## 3. O cruzado no DES e a transferência

### 3.1 Pode aumentar a potência?

**Sim, mas as injeções não reproduziram a magnitude observada.** Usei as respostas empíricas suave e por células de C6 nos mapas reais de P10 r e z, com resposta 1 onde faltam exposições. Apliquei as superfícies salvas, sem reajustá-las às contagens. Trata-se de um modelo de seeing com a geometria do DES e as leis de C6 do Sul. Não garante que a relação no DES seja idêntica à do restante do Sul.

Ajustei 16 e 18 mapas no próprio recorte. Escrevendo a₁₈ = a₁₆ + d, a diferença de potência é |d|² + 2 Re(a₁₆* d) + N₁₆ − N₁₈, com os dois primeiros termos somados e normalizados na banda. A projeção é ortogonal na métrica de área dos pixels. O cruzado numa banda pode ter qualquer sinal.

| Cenário no DES, ℓ 2–4 | Aumentos em 768 | Aumentos antes do desconto de ruído | Cruzado positivo | Maior cruzado (×10⁻⁵) |
|---|---:|---:|---:|---:|
| Limpo | 219 | 194 | 121 | 1,613 |
| Seeing suave | 26 | 24 | 3 | 0,218 |
| Seeing por células | 27 | 26 | 5 | 0,239 |

As frequências agregam os seis pontos com o mesmo peso. Os cenários usam os mesmos céus. Na semente 1.767.284 (+10), com células, a potência passa de 3,072 para 3,590 em unidades de 10⁻⁵. A contribuição de d é +0,258, o cruzado +0,239 e o ruído +0,020. O maior aumento com seeing foi 1,283. Nenhuma realização atingiu o cruzado +3,44 ou o aumento +10,20 de C12. No nulo, com seeing suave, a média do cruzado é −5,63 e a potência média cai 3,15. Esses cenários demonstram o mecanismo, sem explicar o excesso específico dos dados.

### 3.2 Correção proposta e teste reservado

Em cada hipótese, região e banda, defini T como a média da potência com 18 mapas dividida pela média de referência com 16 nos limpos. Usei as 160 sementes de calibração e testei P₁₈/T contra P₁₆ limpo nos 128 céus pareados. O numerador limpo isola a transferência da projeção. Trocar o numerador pela média sob seeing testa a dependência da seleção. É uma correção de média relativa aos 16, sem recuperar todos os modos perdidos ou o espectro de céu cheio.

| Cenário usado no numerador e no teste | T no DES em 2–4 | T no DES em 5–7 | Viés abaixo de 0,2 σ₁₆ | Erro RMS não aumentou |
|---|---:|---:|---:|---:|
| Limpo | 0,796–0,884 | 0,865–0,918 | 12/12 | 11/12 |
| Suave | 0,757–0,876 | 0,864–0,970 | 12/12 | 11/12 |
| Células | 0,767–0,889 | 0,884–0,995 | 12/12 | 7/12 |

Em 2–4 no nulo, T suave = 0,876 leva o viés de −0,332 para −0,180 σ₁₆ e a razão de erros RMS é 0,848. Com células, T = 0,889 leva de −0,314 para −0,178 σ₁₆ e a razão é 0,865. Nas duas bandas do DES, aplicar a transferência limpa aos casos suave e por células evita aumento de erro em 9/12 e 6/12, respectivamente. Calibrar em suave e testar em células dá 6/12, e a troca inversa dá 12/12. Esses resultados são condicionais à resposta e a f_NL.

**Decisão.** A transferência específica melhora o erro nos 12 testes com seeing em 2–4 do DES. O conjunto das duas bandas falha no critério estrito de não piorar em nenhuma célula. As pioras com a calibração correspondente ficaram abaixo de 1%. Não alterei os perfis congelados nem apliquei fatores aos dados. Uma correção média multiplicativa também não explica um cruzado observado tão fora do intervalo simulado.

![Distribuição do cruzado e razão de erros RMS da correção.](../saidas/c14/figuras/seeing.png)

Ver [decomposição](../saidas/c14/decomposicao.csv), [componentes pareados](../saidas/c14/componentes.csv.gz) e [transferências por campanha, hipótese e banda](../saidas/c14/transferencia.csv).

## 4. Abertura única e decisão

**Ainda não dá para reportar f_NL como medida cosmológica.** Registrei o [veredito](../saidas/c14/veredito.json), a [auditoria](../saidas/c14/auditoria.json) e as [assinaturas anteriores à abertura](../saidas/c14/antes_da_abertura.sha256) antes de ler em uma única operação as quatro colunas de contagens. Guardei somente as bandas e a decomposição para reprodução. Não alterei o estimador, a grade ou os limites.

A mista global aceita apenas +25 nos seis nós. Nesse nó o escore é 6,40 ante limite 10,29, mas a qualidade absoluta do ajuste é ruim. Só um dos 160 limpos de calibração dá resíduo perfilado tão alto ou maior. Com uma unidade somada ao numerador e denominador, **p = 2/161 = 0,0124**, abaixo de 0,05. Em +50 a adequação isolada dá 25/161, mas o escore 138,25 ultrapassa o limite 46,33. Nenhum ponto da mista satisfaz as duas condições. A falha prévia nas simulações já impedia uma estimativa.

| Método | Mínimo exploratório do perfil | A no mínimo | Nós aceitos na inversão |
|---|---:|---:|---|
| 16 | +29,0 | 1,094 | +25 |
| 18 | +30,5 | 1,093 | +25 |
| 21 | +30,5 | 1,092 | +25 |
| Mista | +30,0 | 1,094 | +25 |
| 18 regionais | +34,0 | 1,071 | nenhum |
| Mista regional | +37,5 | 1,059 | nenhum |

Os mínimos da tabela são diagnósticos na extrapolação da média de C9. Na mista, a interpolação dos limites entre os nós daria [23,86, 39,75]. Esse conjunto não é um intervalo cosmológico validado. Os comparadores regionais deixam a região interpolada entre nós sem aceitar nenhum ponto efetivamente calibrado.

A abertura reproduziu no DES o salto de 3,978 para 14,180 × 10⁻⁵ em ℓ 2–4. Na mesma unidade, |d|² = 6,742, cruzado = +3,440 e correção de ruído = +0,020. A falta de cruzados dessa amplitude nas simulações e a falha da seleção inédita são motivos independentes para não interpretar os mínimos como detecção. A injeção inédita é um teste de robustez, sem demonstrar que essa seja a contaminação presente no céu.

Resultados em [diagnóstico dos perfis](../saidas/c14/diagnostico.csv), [escores e adequação por nó](../saidas/c14/dados_nos.csv) e [decomposição por campanha](../saidas/c14/dados_seeing.csv).

## Como reproduzir

Na raiz do projeto, com os insumos locais de C3, C6, C9 e C12 e o ambiente do projeto, a execução abaixo reproduz as etapas. A linha do lote processa todas as partes localmente ou completa apenas os arquivos ausentes depois de copiar os do Colab. Use a pasta da rodada com o plano congelado. Os arquivos de contagens, treino, bandas e abertura são reutilizados quando presentes.

```bash
mkdir -p saidas/c14/{cache,figuras}
export TMPDIR="$PWD/saidas/c14/cache" MPLCONFIGDIR="$PWD/saidas/c14/cache"
export XDG_CACHE_HOME="$PWD/saidas/c14/cache" PYTHONPATH="$PWD" MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
sha256sum -c src/fnl/congelado14.sha256
.venv/bin/python -B scripts/c14_preparar.py
.venv/bin/python -B scripts/c14_pacote.py
.venv/bin/python -B scripts/c14_lote.py --somente-lote --jobs 3 --saida saidas/c14/lote
.venv/bin/python -B scripts/c14_replicar.py
.venv/bin/python -B scripts/c14_bandas.py
.venv/bin/python -B scripts/c14_validar.py
.venv/bin/python -B scripts/c14_seeing.py
.venv/bin/python -B scripts/c14_testes.py
.venv/bin/python -B scripts/c14_figuras.py
.venv/bin/python -B scripts/c14_dados.py
```

A [auditoria automatizada](../scripts/c14_testes.py) verificou a integridade do pacote, partições, treino, conjuntos vazios e desconexos, limites de ordem, cobertura, consistência dos perfis e identidade da decomposição. O [registro dos testes](../saidas/c14/testes.log) foi concluído antes da abertura.
