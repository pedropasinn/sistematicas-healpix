# Rodada 7 · dependência do contexto e transporte da calibração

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
