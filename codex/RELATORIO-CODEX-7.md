# Rodada 7 · dependência do contexto e transporte da calibração

**Decisão após a avaliação. Avançar com cinco partes espaciais (CF5) e comparar com e sem I na A100.** Em NSIDE 64, CF5 + I melhora F em quatro famílias, preserva os nulos e passa pelos valores centrais de A nas quatro não aditivas. O maior deslocamento pareado dessas quatro cai de 0,199 para 0,047 σ_ref com I. A perda do cruzado em grandes escalas persiste. Fora do prior, a interação de 5% deixa +1,795 σ_ref de deslocamento mesmo após I. Não usaria esses pesos diretamente em dados cosmológicos.

[Diagnóstico visual](../saidas/c7/diagnostico.png) · [Placar](../saidas/c7/placar.csv) · [Pacote para Colab](../saidas/c7/c7_colab.zip) · [Execução](#5-execução-e-verificação)

## Plano antes de medir as variantes

Repito o [teste da rodada 5](RELATORIO-CODEX-5.md) em NSIDE 64 nos mesmos 50 campos lognormais 0–49 e 10 gaussianos do piloto. É desenvolvimento em padrões e sementes conhecidos. Uso sempre o mesmo estimador fatorial de A com densidade de desenho, σ_ref do limpo bruto, a mesma geometria de 23.838 pais e os mesmos pseudoespectros com subtração de ruído. A régua para liberar o script da A100 é a conjunção dos valores centrais anteriores.

1. RMS relativo de F menor que o da projeção linear 16 em pelo menos 3 das 5 famílias.
2. Perturbação em módulo do auto nos limpos frente ao bruto menor que a do bloco 8 em ℓ 2–9 e 80–129, nos dois lotes. Mostrar também remoção com sinal, pois o bloco acrescenta potência na banda alta.
3. Viés absoluto |média(Â)−1| abaixo de 0,2 σ_ref nas quatro famílias não aditivas. Mostrar separadamente Δ frente ao limpo pareado, incerteza e deslocamento próprio − outro.

Os testes extras fora do prior medem transporte sem alterar a régua. Não recalibro nos 50. Usarei primeiro duas e cinco partes de blocos NSIDE 8, depois mínimos quadrados generalizados com S + N e por fim um termo de invariância com o mesmo F em quatro realizações. Em todos os casos usarei o prior largo da rodada 5, com os momentos de treino salvos. A origem dos pesos será trocada em todas as combinações i,j de cada família fixa.

Para H + I, fixo de antemão o largo original como H comum, para distinguir calibração de mudanças no ajuste. Repetirei com a extensão P10 r e z. Em 1.536 campos novos, sementes 30.000–31.535, vou medir a transferência de potência em bandas e o deslocamento de A contra o limpo pareado, condicionando nos pesos da mistura e na amplitude estimada de F. Calibro a resposta multiplicativa. A aditiva fica como teste de quebra de pureza. A calibração não altera os mapas, só as estatísticas. Repetirei a interação poeira × seeing e a mesma ondulação ortogonal a Q da rodada 5. O teste extra de resposta direta a P10 verifica se as duas novas colunas são utilizadas.

## 1a. Contexto espacial

**As duas divisões passam pelos valores centrais.** Escolho cinco partes para preparar o teste em 256, pelo menor erro de F nas cinco famílias entre as duas divisões. A tabela usa unicamente os critérios registrados. A decisão não equivale a uma demonstração de equivalência com 95% de confiança.

Sorteio os pais 8 inteiros com semente 42, excluindo somente a parte de aplicação. Estimo o monopolo e o contexto no complemento. A primeira inversão ordinária falhou pela perda de posto. Passei a trabalhar na base observável da matriz de Gram centrada, descartando autovalores ≤ 10⁻⁷. O posto ficou em 55 e 54 nas metades e em 55, 55, 54, 55, 55 nos quintos. Para matriz U das direções observadas e segundo momento Sₖ dos alvos simulados, a previsão usa SₖU(UᵀSₖU + N)⁻¹c. Estimo N com os 1.536 nulos de treino e 20% de regularização pela forma de Poisson de mesmo traço. Calibro o máximo de evidência das partes nos 384 nulos separados. Junto as previsões, imponho o piso e normalizo uma vez por céu.

| Família | RMS linear 16 (%) | RMS 2 / 5 (%) | Próprio − outro H | Próprio − outro 2 | Próprio − outro 5 | Viés de A 2 / 5 |
|---|---:|---:|---:|---:|---:|---:|
| Linear | 1,124 | 1,680 / 1,428 | −0,313 | +0,002 ± 0,018 | −0,004 ± 0,015 | +0,099 / +0,020 |
| Não linear | 2,658 | 1,101 / 0,921 | −0,139 | −0,002 ± 0,015 | +0,009 ± 0,013 | −0,040 / −0,065 |
| Halo | 1,313 | 0,847 / 0,733 | −0,060 | +0,014 ± 0,007 | +0,017 ± 0,006 | −0,082 / −0,099 |
| Degrau | 1,366 | 1,006 / 0,704 | −0,086 | +0,019 ± 0,012 | +0,023 ± 0,008 | −0,056 / −0,111 |
| Aditiva | 1,093 | 0,665 / 0,429 | −0,040 | +0,013 ± 0,009 | +0,015 ± 0,005 | −3,042 / −3,068 |

Amplitude em σ_ref = 0,019164, erros de um desvio padrão por jackknife de céu inteiro com σ_ref fixo. Próprio − outro é o contraste da diagonal e da média dos 2.450 pares fora dela na matriz de amplitudes. O teste mede a dependência conjunta do sinal e do ruído. A redução vem acompanhada de maior variância dos pesos. Na linear com cinco partes, Δ contra o limpo é −0,003 do oráculo + 0,205 de outro − oráculo − 0,004 de próprio − outro = +0,199 ± 0,017, antes do arredondamento. O limpo já está em −0,179, daí o viés absoluto pequeno. Com duas partes Δ é +0,278 ± 0,028. A distinção importa para o transporte.

[Resultados de duas partes](../saidas/c7/cf2_resumo.csv) · [Cinco partes](../saidas/c7/cf5_resumo.csv) · [Controle original](../saidas/c7/H_resumo.csv)

## 1b. Branqueamento pelo modelo de covariância

Usei o contexto GLS com intercepto e precisão (S + N)⁻¹, resolvendo 56 sistemas por gradientes conjugados com tolerância relativa 10⁻⁶. S usa a projeção harmônica mascarada até 191, o Cℓ nativo com janela de disco adicional para o pai e uma diagonal para a variância não resolvida dos pares de filhos. N é diagonal de Poisson. Aproximo as formas dos pais e desprezo a correlação da parte não resolvida. Não uso o δ de validação. Reestimo a covariância do contexto nos nulos simulados.

O [GLS](../saidas/c7/gls_resumo.csv) ganha em F nas cinco famílias, com RMS de 1,090%, 0,751%, 0,602%, 0,500% e 0,360%, na ordem da tabela. A dependência cai só parcialmente. Na linear, próprio − outro = −0,232 ± 0,014 σ_ref e o viés = −0,292. Só o halo passa em A. Ponderar os modos pelo ruído melhora a estimação de F, mas os mesmos modos continuam informando o contexto e A.

## 1c. Invariância a campo fixando a seleção

Para cada um dos sete componentes gerei 384 seleções e usei quatro δ com Poisson independente por seleção. Estimei Wₖ, a covariância do contexto dentro de cada F, com divisor três. Acrescentei ao risco quadrático de cada cabeça linear Lₖ a penalidade 2 tr(Lₖ Wₖ Lₖᵀ), equivalente à variância média por área das previsões antes de combinar e truncar. Mantive decisão e probabilidades de mistura de H. Essa versão penaliza a dependência contínua por componente, deixando livre a escolha do componente.

| Família | Próprio − outro GLS | Próprio − outro invariância | RMS invariância (%) | Viés de A invariância |
|---|---:|---:|---:|---:|
| Linear | −0,232 ± 0,014 | −0,265 ± 0,013 | 1,200 | −0,312 |
| Não linear | −0,103 ± 0,008 | −0,115 ± 0,010 | 0,833 | −0,211 |
| Halo | −0,054 ± 0,005 | −0,051 ± 0,005 | 0,667 | −0,175 |
| Degrau | −0,062 ± 0,007 | −0,077 ± 0,007 | 0,567 | −0,230 |
| Aditiva | −0,037 ± 0,004 | −0,029 ± 0,003 | 0,304 | −3,123 |

[Invariância](../saidas/c7/invariante_resumo.csv) reduz o módulo da dependência nas cinco linhas frente a H, mas passa em A só no halo. Aumentar indefinidamente a penalidade levaria as cabeças para zero nas direções ruidosas, inclusive nas informativas.

## 2. Especificação da calibração

Além de H e da futura extensão P10, aplicarei o mesmo procedimento à divisão de cinco partes por ter passado na etapa anterior. Nos 1.536 campos novos, reservo os últimos 256 para medir transporte dentro do prior. Nos primeiros 1.280 ajusto por momentos a razão corrigido/limpo em cada uma das seis bandas e o deslocamento Â corrigido − Â limpo. Os regressores são as probabilidades dos componentes do contexto completo e a amplitude RMS da seleção estimada, multiplicados pela fração ativa. Sem ativação a correção é identidade. Para os dois H sem divisão e para a divisão em cinco, usarei os mesmos campos, seleções multiplicativas e ruído, incluindo seleções com forma estelar sem diluição. Não usarei o tipo verdadeiro no ajuste. Cada par compartilha δ e Poisson por desbaste e superposição.

### Ajuste de I

Para cada céu tomo como x as probabilidades dos componentes e (RMS(F̂−1)−0,04)/0,04, multiplicados pela fração ativa de área. Uso momentos das versões com e sem contaminação. Para A ajusto Δ̂ = xᵀb ao deslocamento pareado e subtraio Δ̂. Para cada banda ajusto R = 1 + xᵀb pela equação Σ x(Y−Y₀) = Σ xxᵀY₀ b, com Y₀ no limpo bruto. Acrescento à matriz uma regularização diagonal de 10 vezes a média de Y₀, ou 10 para A. Divido o espectro corrigido por R, sem fazer razões céu a céu no treino. Ajusto o auto e, separadamente, a transferência do cruzado como diagnóstico. O cruzado exige acesso ao campo latente e não entra na inferência de A nem do auto.

Se a mesma calibração aditiva de A acompanha cada mapa de pesos j, a diferença próprio − outro fica **exatamente inalterada**. O termo Δ̂ⱼ aparece com o mesmo peso nas duas médias. I pode remover um deslocamento médio e ainda deixar o mapa dependente do campo. Os erros da validação condicionam nos coeficientes calibrados.

## 3. Ampliação da base

Li apenas P10 r e z de `saidas/c3/atributos.npz` além da identificação de pixel, conferi o alinhamento dos filhos, centrei as duas colunas por área no suporte observado do Sul e completei com zero fora dele antes de agregar. Mantive as 55 direções antigas e ortogonalizei os dois resíduos contra elas. Acrescentei um componente com 3.072 tendências simuladas de P10, sem introduzir produtos com outros mapas. O contexto de 57 colunas usa os momentos originais no bloco antigo, covariância dos nulos para as duas novas colunas e 40% das covariâncias cruzadas empíricas. Recalibrei o limiar em 384 nulos de treino separados.

O [P10 sem I](../saidas/c7/P10_resumo.csv) dá RMS de 1,250%, 0,831%, 0,660%, 0,577% e 0,375%. Seu próprio − outro fica em −0,313, −0,139, −0,060, −0,086 e −0,040 σ_ref. As cinco injeções praticamente não distinguem as duas bases. A [seleção cega da rodada 6](RELATORIO-CODEX-6.md) media previsão de contagens no Sul, objetivo distinto da recuperação destas seleções.

## 4. Resultado da calibração e transporte

O [placar automático](../saidas/c7/placar.csv) libera **CF5, com e sem I**, CF2, H+I e P10+I. CF5 designa o contexto com cinco partes. H é o largo original. Os seis mapas de correção testados se abstiveram nos 50 nulos lognormais e nos dez gaussianos, logo I também foi identidade. Em todos, a remoção no limpo foi zero até precisão numérica. Em ℓ 2–9 e 80–129, o bloco 8 removeu +11,911% e −0,265% nos lognormais e +7,561% e −0,247% nos gaussianos. Em 80–129 a desigualdade estrita com sinal não passa, exatamente como na rodada anterior. O critério registrado usa o módulo da perturbação. [Autos e cruzados nos nulos](../saidas/c7/nulos.csv).

| Método | Vitórias em F | Não aditivas com viés dentro do limite | Maior módulo do viés nas quatro (σ_ref) |
|---|---:|---:|---:|
| H | 4/5 | 1/4 | 0,334 |
| CF2 | 4/5 | 4/4 | 0,099 |
| CF5 | 4/5 | 4/4 | 0,111 |
| GLS | 5/5 | 1/4 | 0,292 |
| Invariância | 4/5 | 1/4 | 0,312 |
| P10 | 4/5 | 1/4 | 0,334 |
| H + I | 4/5 | 4/4 | 0,196 |
| CF5 + I | 4/5 | 4/4 | 0,165 |
| P10 + I | 4/5 | 4/4 | 0,197 |

O viés pontual favorece CF2 e CF5 sem I porque o deslocamento positivo compensa o limpo baixo. Para CF5 puro, os [intervalos marginais de 95%](../saidas/c7/intervalos_cf5.csv) por 10.000 reamostragens dos 50 céus não cabem no orçamento em nenhuma das quatro. Na linear, o intervalo de Δ pareado é [0,158, 0,257]. A liberação é para testar resolução. Não há demonstração de precisão cosmológica.

### Resposta em A

Deslocamento pareado em σ_ref do lote original, inclusive para a reserva de 256 céus. Cada seta compara o mesmo H antes e depois de I. EP na última coluna para o valor calibrado.

| Caso | H | P10 | CF5 |
|---|---:|---:|---:|
| Reserva do prior | −0,081 → −0,0002 | −0,082 → −0,001 | +0,112 → +0,016 ± 0,009 |
| Linear | −0,155 → −0,017 | −0,155 → −0,018 | +0,199 → +0,047 ± 0,019 |
| Não linear | −0,050 → +0,013 | −0,050 → +0,013 | +0,114 → +0,020 ± 0,017 |
| Halo | −0,006 → +0,023 | −0,006 → +0,024 | +0,080 → +0,032 ± 0,011 |
| Degrau | −0,055 → +0,002 | −0,055 → +0,001 | +0,068 → +0,014 ± 0,011 |
| Aditiva | −2,947 → −2,921 | −2,947 → −2,920 | −2,889 → −2,936 ± 0,017 |
| Interação 1% | +0,088 → +0,089 | +0,088 → +0,089 | +0,094 → +0,093 ± 0,011 |
| Interação 3% | +0,590 → +0,642 | +0,590 → +0,640 | +0,802 → +0,768 ± 0,030 |
| Interação 5% | +1,568 → +1,686 | +1,571 → +1,687 | +1,917 → +1,795 ± 0,050 |
| Ortogonal | +2,518 → +2,518 | +2,518 → +2,518 | +2,518 → +2,518 ± 0,054 |

[H](../saidas/c7/H_resposta.csv) · [P10](../saidas/c7/P10_resposta.csv) · [CF5](../saidas/c7/cf5_resposta.csv). Em CF5+I, os vieses absolutos com sinal nas quatro não aditivas são −0,132, −0,159, −0,147 e −0,165 σ_ref, com EP de 0,138 a 0,143. CF5+I diminui os quatro deslocamentos em relação ao limpo. A família aditiva continua dominada pela diluição.

### Resposta em escala

Razão de médias frente ao limpo bruto em ℓ 2–9 para CF5. R é a média da transferência prevista em cada contexto. A divisão é feita por céu. As razões agregadas não são necessariamente o quociente das colunas de médias.

| Caso | R auto | Auto antes → depois | Cruzado antes → depois |
|---|---:|---:|---:|
| Reserva | 0,957 | 0,961 → 1,005 | 0,936 → 0,995 |
| Linear | 0,930 | 0,933 → 1,002 | 0,885 → 0,968 |
| Não linear | 0,970 | 0,946 → 0,975 | 0,951 → 0,987 |
| Halo | 0,977 | 0,969 → 0,993 | 0,956 → 1,005 |
| Degrau | 0,949 | 0,941 → 0,992 | 0,943 → 1,000 |
| Interação 5% | 0,945 | 1,912 → 2,024 | 0,873 → 0,935 |

**A troca de pesos e a transferência de modos medem efeitos diferentes.** Na linear CF5 quase zera próprio − outro em A, mas o cruzado em 2–9 perde 11,54 ± 1,12% antes da calibração e ainda 3,18 ± 1,28% depois. Mesmo sem pixels comuns, os blocos compartilham modos longos. O auto calibrado em 1,002 ± 0,022 oculta essa diferença. Em 80–129 na reserva, o auto CF5 vai de 1,00155 para 1,00055 ± 0,00020. A calibração é uma razão efetiva a A = 1, não uma derivada em amplitude nem inversão de uma matriz de acoplamento.

[Seis bandas H](../saidas/c7/H_transferencia.csv) · [P10](../saidas/c7/P10_transferencia.csv) · [CF5](../saidas/c7/cf5_transferencia.csv).

### Por que os mapas adicionais não bastam

Como controle positivo injetei uma combinação padronizada 0,8 P10 r − 0,6 P10 z, RMS de 3,5%, compartilhando ruído com o limpo. A representação passa de 62,65% para 100% da variância. O RMS de erro de F cai de **2,567% para 0,399%**, e ΔA antes de I passa de +0,285 a −0,022 σ_ref. A ativação foi de 98% e 100%. O ganho existe quando o termo ausente é a própria direção de seeing.

Na interação EBV × PSFSIZE, repetindo os mesmos sorteios da rodada 5, a fração de variância representável passa de 33,76% a 36,56%. Os erros em 1%, 3% e 5% passam de 1,001%, 2,819% e 4,524% para 1,001%, 2,821% e 4,526%. A 5% o auto P10 em 2–9 sobe de 1,791 para 1,972 com I. A ondulação original só projeta 0,014% da variância nas duas direções adicionais. Nenhum dos 50 casos dispara a correção e o erro fica em 5,033%. Não forcei nova ortogonalização após adicionar P10.

O limite é de identificação com esse resumo. Duas seleções distintas podem produzir o mesmo contexto de primeira ordem. A regressão de I aprende a média condicional do erro no simulador. Se a parcela ausente muda, a correção pode ter até o sinal errado. Duas colunas lineares novas não reproduzem produtos arbitrários. A extrapolação também não separa intrusos de seleção multiplicativa.

## 5. Execução e verificação

### Colab com A100

Extraia [c7_colab.zip](../saidas/c7/c7_colab.zip) numa pasta persistente e execute a partir da raiz extraída. As duas etapas são retomáveis repetindo os comandos. O [primeiro script](../scripts/c7_a100.py) entrega CF5 e o [segundo](../scripts/c7_a100_i.py) recalibra I na própria resolução. Nenhum depende das saídas locais anteriores.

```bash
python -B scripts/c7_a100.py
python -B scripts/c7_a100_i.py
```

O primeiro usa por padrão NSIDE 256, CUDA, 1.536 campos de treino, 384 de limiar e 50 de teste. Instala os pacotes ausentes e usa os dados DESI locais ou baixa os arquivos necessários sob `saidas/c7/desi`. O aumento e o Poisson de treino e as projeções dos nulos usam GPU. CAMB, HEALPix, o fluxo adicional dos nulos e a validação usam CPU. O ajuste linear nas contagens do catálogo entra só na regeneração da injeção reservada da rodada 1 após congelar o modelo. São os mesmos números de semente. Versões diferentes das bibliotecas podem alterar a reprodução bit a bit.

Em `saidas/c7/a100/ns256/` ficam a assinatura, o checkpoint de momentos a cada 32 campos, a base, cinco operadores, um arquivo por céu, `resumo.csv` com próprio − outro e `potencia.csv` com os nulos. O segundo script usa os operadores congelados e CPU, refaz 1.536 pares novos, guarda blocos de 32 e grava em `I/` a reserva, os coeficientes e os CSV por céu e banda. Garanta espaço para os bancos, cerca de 5,1 GB juntos em 256, mais operadores, validação e dados. Recomendo pelo menos 12 GB livres. Preserve a pasta entre sessões e use outro `--nome` se alterar o modelo. A comparação P10 foi feita só em 64.

### Reprodução local

Na raiz com os dados, mocks, banco e checkpoints da rodada 5 e os atributos da rodada 3. Para gerar do zero os resultados locais, use uma pasta de saídas c7 nova. Os arquivos de simulações e pares são reutilizados por semente e configuração de métodos. Em caso de alteração do gerador ou dos ajustes locais, os arquivos de pares antigos não devem ser reaproveitados.

```bash
.venv/bin/python -B scripts/c7_banco.py
.venv/bin/python -B scripts/c7_contexto.py cruzado gls invariante
.venv/bin/python -B scripts/c7_calibrar.py H cf5
.venv/bin/python -B scripts/c7_contexto.py P10
.venv/bin/python -B scripts/c7_calibrar.py P10
.venv/bin/python -B scripts/c7_resultados.py
.venv/bin/python -B scripts/c7_figura.py
```

Ensaio de execução reduzido dos scripts do Colab, sem usar esses números no placar.

```bash
.venv/bin/python -B scripts/c7_a100.py --ns 64 --dispositivo cpu --treino 96 --calibracao 32 --ceus 3 --nome teste --parar-apos 32
.venv/bin/python -B scripts/c7_a100.py --ns 64 --dispositivo cpu --treino 96 --calibracao 32 --ceus 3 --nome teste
.venv/bin/python -B scripts/c7_a100_i.py --ns 64 --nome teste --pares 64
.venv/bin/python -B scripts/c7_testes.py
```

Retomei o treino em 32 e depois recarreguei os operadores e a validação concluída, com resumo idêntico. A calibração local principal também retomou os 512 pares salvos após uma interrupção. Os [cinco testes](../saidas/c7/testes.log) conferiram regeneração das contagens das seis versões nos três primeiros céus, identidade de I, reprodução das interações, representação de P10 e exclusão dos próprios pixels até a normalização global. A auditoria do placar confere a soma da decomposição, a igualdade com H da rodada 5 e as estatísticas antes de I. Verifiquei o pacote extraído e as interfaces dos dois scripts. Não executei o download remoto, a GPU ou NSIDE 256. O objetivo da próxima execução é verificar se a transferência de potência e a decomposição sobrevivem à mudança de resolução.
