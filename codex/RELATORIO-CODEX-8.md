# Rodada 8 · Calibração da pureza e inferência conjunta

**A calibração resolveu o custo de largura nos mocks, mas a rodada não passou nos três critérios.** Com uma medição independente simulada da fração estelar, o HMC livre trouxe o custo da aditiva a 5,6% em NSIDE 64 e 9,6% em 128. O viés absoluto permaneceu em −0,257 e −0,432 σ_ref. No controle sem intrusos, o modelo restrito reduziu o falso positivo de 2,010% para 0,051% em 64. Usar literalmente a fração observada no DESI para os mocks de 3% reintroduziu a perda de quase 6% de potência.

**O DESI muda a interpretação física.** Com 2,19 milhões de espectros de qualidade, a fração estelar corrigida ficou entre 0,138% e 0,366%, com forte dependência do mapa de estrelas. No bin 1 real a medição direta com HMC deu A = 1,0578 [1,0433, 1,0718] em 64. Em 128 a estimativa reponderada deu 1,2122 [1,1992, 1,2251]. A variação com escala e bin é muito maior do que permitiria a incerteza de pureza. Recomendo manter uma normalização de intrusos por bin e modelar a dependência do espectro com escala e redshift antes de interpretar A cosmologicamente.

Os pilotos e análises locais terminaram. O pacote da A100 foi entregue para execução por Claude. Os resultados abaixo não incluem a rodada longa em CUDA.

[Estrelas e mapas](../saidas/c8/estrelas.png) · [Ganho por bin](../saidas/c8/ganho.png) · [Dados reais](../saidas/c8/reais_campo.csv) · [Pacote final da A100](../saidas/c8/c8_a100_desi.zip)

## Critérios congelados · HMC com calibração simulada

O modelo livre permite que a seleção das galáxias e a taxa de intrusos respondam ao mesmo mapa estelar. Cada versão de cada céu recebe a medição externa simulada de dez mil rótulos descrita abaixo. Os limites exigem |viés| < 0,2 σ_ref, cobertura de 55% a 80% e razão de meias larguras médias < 1,20 em **cada** família. A referência limpa sem mitigação da rodada 4 tem σ_ref de 0,01563 em 64 e 0,01063 em 128. São os mesmos 50 e 32 céus, respectivamente. As resoluções se sobrepõem.

| NSIDE | Família | Â médio | Viés / σ_ref | Cobertura | Largura / ref. | ΔA pareado ± EP |
|---:|---|---:|---:|---:|---:|---:|
|64|Limpa|0,99698|−0,193|54%|1,003|+0,00041 ± 0,00028|
|64|Não linear|0,99728|−0,174|58%|1,005|+0,00071 ± 0,00041|
|64|Aditiva|0,99598|−0,257|56%|1,056|−0,00059 ± 0,00053|
|128|Limpa|0,99723|−0,261|46,9%|1,014|+0,00087 ± 0,00058|
|128|Não linear|0,99754|−0,232|53,1%|1,027|+0,00119 ± 0,00070|
|128|Aditiva|0,99541|−0,432|50%|1,096|−0,00094 ± 0,00089|

**Só a não linear em 64 passou nos três limites.** O custo na aditiva passou com margem. No bootstrap de 5.000 reamostragens pareadas, os intervalos de 95% para a razão de larguras foram [1,038, 1,074] e [1,050, 1,144]. A estimativa média de p ficou em 3,003% e 2,967%. Em 64 a correlação posterior média A × p caiu de 0,779 no livre misto de C4 para 0,257 e a razão de larguras caiu de 1,784 para 1,056. O prior e o transporte mudaram juntos. A evidência independente por momentos está na seção dos quatro bins.

**A média absoluta e a cobertura continuam limitantes.** A referência original já tinha viés de −0,220 e −0,343 σ_ref e cobertura de 50% e 53,1%. A aditiva acrescentou −0,038 e −0,089 σ_ref. Os erros padrão do viés absoluto foram 0,150 e 0,195 σ_ref. As coberturas de 28/50 e 16/32 têm intervalos binomiais exatos de 95% [41%, 70%] e [32%, 68%]. Não subtraí o viés da referência, nem alarguei os intervalos com base nesses céus. Os cálculos não isolam quanto da subcobertura vem da flutuação do lote, da aproximação de covariância e das cadeias curtas.

**Gêmeos sem intrusos.** Nos primeiros oito céus de 64 com resposta puramente multiplicativa de mesma média, o modelo restrito de C4 produziu p = 2,010% e ΔA = +0,04340. Com rótulos simulados, deu 0,051% e +0,00242 ± 0,00105. O livre deu 0,041% e +0,00003 ± 0,00097. Em 128 os deslocamentos foram +0,00093 ± 0,00054 e −0,00095 ± 0,00047. O falso positivo grande desaparece, mas resta um resíduo no restrito de 64. A gaussiana truncada contínua também impõe uma média positiva perto de zero. Não permite testar uma massa de probabilidade em p = 0. [Resumo HMC](../saidas/c8/resumo_campo.csv) · [278 ajustes](../saidas/c8/campo.csv) · [Ganho por calibração e por bin](../saidas/c8/ganho.png).

## Auditoria inicial

O catálogo principal contém TARGETID, posições, seleção e photo-z. O Z_SPEC está no arquivo auxiliar alinhado `more/dr9_lrg_pz.fits`. Nas 12.392.209 linhas, só há −99 e redshifts positivos acima de 0,01. Não há SPECTYPE nem ZWARN. A fração nula de redshifts próximos de zero nesse arquivo é consequência do suporte da amostra. Ela não mede a pureza. Cruzei [zpix-main-dark do DESI DR1](https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/zcatalog/v1/) diretamente por TARGETID. Conferi os 11.289.738.240 bytes do FITS com a [soma SHA-256 publicada](https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/zcatalog/v1/redux_iron_zcatalog_v1.sha256sum).

A fração de 3% dos mocks é sintética. Separei o teste de transportar literalmente a calibração real do teste de reproduzir o procedimento de medição com espectros simulados. Assim o prior dos céus artificiais tem uma observação independente, com ruído, e pode errar.

## Fração de estrelas no DESI

Dos 9.322.657 alvos fotométricos, 2.188.432 têm espectros utilizáveis pelos cortes abaixo. São 4.968 estrelas. Os erros na coluna ajustada são de jackknife espacial. A última coluna inclui as escolhas sistemáticas na incerteza adotada para o prior.

| Bin | Alvos | Espectros bons | STAR | Bruta | Ajustada ± EP | Intrusos por grau² | σ do prior em p.p. |
|---:|---:|---:|---:|---:|---:|---:|---:|
|1|1.414.337|333.523|477|0,143%|0,138 ± 0,009%|0,113|0,051|
|2|2.551.779|597.265|910|0,152%|0,140 ± 0,011%|0,207|0,052|
|3|2.799.592|655.734|1.258|0,192%|0,176 ± 0,013%|0,286|0,054|
|4|2.556.949|601.910|2.323|0,386%|0,366 ± 0,022%|0,543|0,056|

A taxa por grau² usa os 17.215,48 graus² observados. **A hipótese de mesma densidade absoluta dos mocks não se transfere ao catálogo.** Há 4,8 vezes mais intrusos por grau² no bin 4 que no 1. Por isso cada bin real tem seu próprio prior. No bin 1, exigir |z| < 0,003 no lugar de STAR dá 0,144%. O teste por redshift é possível no catálogo espectroscópico completo.

| Bin | Estrelas Q1 → Q5 | E(B−V) Q1 → Q5 | Profundidade z Q1 → Q5 |
|---:|---|---|---|
|1|0,048 ± 0,010 → 0,348 ± 0,027|0,103 ± 0,032 → 0,231 ± 0,021|0,153 ± 0,022 → 0,050 ± 0,010|
|2|0,043 ± 0,008 → 0,325 ± 0,029|0,047 ± 0,014 → 0,206 ± 0,021|0,134 ± 0,014 → 0,110 ± 0,037|
|3|0,092 ± 0,013 → 0,379 ± 0,024|0,056 ± 0,013 → 0,275 ± 0,028|0,167 ± 0,015 → 0,170 ± 0,071|
|4|0,116 ± 0,013 → 0,924 ± 0,082|0,124 ± 0,019 → 0,670 ± 0,059|0,370 ± 0,028 → 0,249 ± 0,069|

Valores em %, do quintil de menor valor ao de maior valor do mapa. A tendência com estrelas aparece nos quatro bins. A de profundidade é muito menos uniforme. Cerca de 27–28% dos alvos estão em blocos de NSIDE 8 sem nenhum espectro aprovado e 2,5–2,7% estão em células regionais sem suporte direto. Todos os estratos têm suporte ao reunir as regiões na estimativa global. Não há garantia de representatividade condicional, sobretudo em DES. [Quintis e regiões](../saidas/c8/tendencias.csv) · [Frações e testes de seleção](../saidas/c8/pureza.csv) · [Figura](../saidas/c8/estrelas.png).

## Dados reais · amplitude e comparação com a projeção linear

A tabela usa a mesma reponderação do HMC em todos os bins, com percentis 16 e 84. As duas últimas colunas aplicam o mesmo estimador por momentos às mesmas contagens e à mesma resolução. A primeira dessas duas colunas projeta uma constante e os 16 mapas lineares em mínimos quadrados ponderados e fixa p = 0. A segunda ajusta a média com a base livre e inclui o prior DESI. A comparação entre essas colunas controla o estimador de potência, mas muda tanto a base da média quanto o tratamento de p.

| NSIDE | Bin | A do campo [68%] | p do campo (%) | A projeção 16 | A momentos + DESI |
|---:|---:|---|---:|---:|---:|
|64|1|1,0566 [1,0420, 1,0716]|0,136|1,0178|1,0248|
|64|2|1,2062 [1,1901, 1,2220]|0,136|1,1521|1,1570|
|64|3|1,3851 [1,3678, 1,4018]|0,174|1,3569|1,3648|
|64|4|1,5085 [1,4882, 1,5286]|0,369|1,4736|1,5002|
|128|1|1,2122 [1,1992, 1,2251]|0,141|1,1292|1,1356|
|128|2|1,3488 [1,3371, 1,3595]|0,135|1,2460|1,2501|
|128|3|1,5532 [1,5400, 1,5647]|0,179|1,4651|1,4715|
|128|4|1,5732 [1,5599, 1,5879]|0,367|1,5272|1,5464|

[Traços resumidos e incertezas](../saidas/c8/reais_campo.csv) · [Momentos com e sem espectros](../saidas/c8/reais_momentos.csv). A [projeção gaussiana da rodada 2](../saidas/c2/conjunta/dados.csv) deu 1,0005 [0,9791, 1,0223] no bin 1 em NSIDE 32. Ela usa ainda outra janela angular e outra verossimilhança. Não atribuo a diferença integral à remoção de estrelas.

**Como os espectros entram.** Modelei a taxa de intrusos como pG em unidades da densidade média do catálogo, com G igual à densidade Gaia normalizada em área. A fração estelar sem flutuação cosmológica é pG/(M+pG), onde M é a resposta de galáxias com intercepto livre. Apliquei a fração pós-estratificada como centro de uma gaussiana truncada sobre p. Isso aproxima a normalização média total por 1. Condicionei nos rótulos dos alvos como informação adicional sobre a composição. Eles provêm do próprio catálogo. A aproximação trata o prior estimado como externo e não propaga a covariância residual entre classificação, seleção de fibras e contagens.

Para cada bin e resolução, amostrei quatro cadeias sob uma gaussiana de centro zero e desvio 0,004 truncada em [0, 0,15]. Reponderei cada estado pela razão entre o prior DESI e essa densidade. Foram 128 passos descartados e 512 ou 384 retidos em 64 ou 128. O tamanho efetivo pelos pesos foi de 433 a 836 antes da autocorrelação. O maior R̂ dos traços brutos de A e p foi 1,009 em 64 e 1,030 em 128. Há incerteza de Monte Carlo, sobretudo em 128. O indicador não certifica convergência do campo inteiro.

**Duas verificações no bin 1 em 64.** Reamostrei diretamente com o prior DESI e obtive A = 1,05777 e p = 0,1375% [0,0880%, 0,1861%]. A diferença de 0,00117 frente à reponderação é da ordem de um décimo da meia largura. Depois substituí G por uma forma espacial empírica de sensibilidade. Ajustei Poisson raro aos alvos espectroscópicos por pixel, com pesos de seleção limitados a 30, incluindo log da densidade estelar, EBV e profundidade z padronizadas. Os coeficientes foram 1,373, −0,052 e −0,147. A forma foi normalizada por área e a resposta de galáxias continuou livre em Gaia. Obtive A = 1,05774 e p = 0,1349%. A forma empírica inclui mapas não estelares e usa os próprios espectros, por isso é apenas um teste de sensibilidade.

**Teste de consistência.** Impor A único às oito estatísticas dos quatro bins, com pₖ distintos e a incerteza do prior propagada em primeira ordem como independente entre bins, deu resíduos quadráticos de 400 em 64 e 613 em 128 para sete graus de liberdade nominais. A covariância foi estimada no céu, portanto não uso esses números como um teste χ² exato. A aproximação de espectro linear com viés 2 fixo em todos os bins é inadequada para interpretar uma amplitude única. O sinal pode incluir evolução do viés, efeitos de pequena escala, inadequação do modelo lognormal e sistemáticas residuais. A pureza observada no bin 1 implica diluição uniforme de cerca de 0,28% em potência. Ela não explica a diferença de aproximadamente 0,156 em A entre as resoluções. A comparação mais informativa agora é impor o mesmo intervalo de multipolos e ajustar viés e forma por bin.

## A100 pronta para execução por Claude

[Pacote final com o prior DESI](../saidas/c8/c8_a100_desi.zip), SHA256 `f7e767d009c34b27227ebe54a2af87c00c0bcfd8c59d2a22341427e9859e114f`. O tuios confirmou a entrega da mensagem 3 ao agente c322ea43 quando ficou pronto o [pacote original](../saidas/c8/c8_a100.zip). A única mudança no pacote final é uma linha adicional no [prior.csv](../saidas/c8/entrada/prior.csv) para o bin 1 real. Ela permite usar `--familias real --prior calibrado`. As cadeias de mocks existentes podem ser retomadas. Subir apenas o ZIP, descompactar na raiz de trabalho, usar o JAX CUDA do Colab. A saída precisa estar no armazenamento persistente. Exemplo após montar Drive:

```bash
unzip -o c8_a100_desi.zip
destino=/content/drive/MyDrive/c8_gpu
python -B scripts/c8_gpu.py --saida "$destino"
python -B scripts/c8_resumir_gpu.py "$destino"
```

O padrão é o modelo livre com transporte conjunto e prior misto de C4. São 4 cadeias independentes em paralelo, 400 passos descartados, 2.000 retidos, 50 céus em 64, 32 em 128 e 4 em 256 nas três famílias. Para priorizar a aditiva, adicionar `--familias aditiva` e depois repetir sem esse argumento. Para testar o prior de espectros simulados, acrescentar `--prior calibrado` (subpasta própria). Os NPZ contêm traços de A, p, a, aceitação e diagnósticos, sem armazenar cada campo latente. A cada 400 passos salva estado, campo e chave aleatória. O mesmo comando retoma e verifica a configuração. Em máquina sem CUDA o script recusa iniciar sem `--cpu`.

Pilotos de quatro cadeias em CPU, por passo conjunto após compilação, cerca de 0,12 s em 64 e 0,42 s em 128. Em 256, o passo 0,46 travou no piloto curto. Reduzi para 0,25 após a varredura de estabilidade, com cerca de 7 s por passo no segundo piloto sob carga. O campo começou subdisperso em 256. Na versão empacotada o primeiro bloco de aquecimento estabiliza o campo mantendo a e p fixos. Repeti o teste dessa alteração em 64. Sem extrapolar CPU para CUDA, o tempo esperado em segundos é aproximadamente 3.600 t₆₄ + 2.304 t₁₂₈ + 288 t₂₅₆ para tempos t de um bloco de 100 na GPU, mais compilação e escrita. Em CPU a ordem de grandeza é de dias. Os pilotos não estimam parâmetros científicos. Testei a igualdade de energia e gradiente com C4 e a retomada bit a bit em CPU. [Estabilidade](../saidas/c8/estabilidade.log) · [Testes](../saidas/c8/testes_gpu.log).

## Céus de quatro bins

Completei os 50 céus em 64 e 32 em 128. O primeiro campo é reproduzido pela mesma sequência de coeficientes e verificado pixel a pixel. Suas contagens são as originais. Para os demais, usei as quatro janelas Iron v0.4, viés 2 e os parâmetros CAMB da rodada 1. Por multipolo, a matriz de correlações do CAMB mistura Gaussianas por Cholesky, com autoespectros gaussianos de cada bin convertidos individualmente. As correlações são impostas no log e a exponenciação altera os cruzados. Em 64 as correlações médias entre vizinhos ficaram em 0,205, 0,243 e 0,487. Em 128, 0,202, 0,240 e 0,485. [Medições por céu](../saidas/c8/correlacoes.csv).

Cada bin recebe ruído Poisson independente condicionado aos campos. Na aditiva assumi a mesma densidade absoluta de intrusos nos quatro bins, com pₖ = p₁ n̄₁/n̄ₖ e o mesmo G. A hipótese é controlada para os mocks. Sua validade no catálogo depende dos espectros.

## Quatro bins · teste de separação por variância

Usei a mesma análise de momentos em um e quatro bins. Para cada bin estimei a média μ com o GAM livre em escala linear, inclusive G, e formei o resíduo fatorial (n/e−μ)²−n/e². A esperança prevista é A V (μ−p₁ rₖ G)², rₖ = n̄₁/n̄ₖ. V é a variância fiducial por pai calculada sobre todos os pares de filhos. Comprimi cada bin em duas somas com pesos V/(V+1/e)² e o mesmo peso vezes (G−1). Estimei a covariância completa dos oito momentos excluindo blocos HEALPix de NSIDE 8 comuns aos quatro bins, refazendo a regressão a cada exclusão. Reestimei a covariância no máximo preliminar. Usei uma quase-verossimilhança gaussiana, integração analítica em A comum e quadratura em p₁. Isto testa informação conjunta de variância e inclui a covariância entre bins. Não é um HMC de quatro campos nem usa todas as correlações angulares.

Em cada céu simulei uma nova medição binomial de 10 mil rótulos, compartilhada pelas duas resoluções e pelos dois tamanhos de análise. O centro é a frequência observada. A incerteza combina o desvio de uma Beta de Jeffreys com piso de 0,0005 em quadratura. Esse piso é uma hipótese de sensibilidade. A distribuição em p é gaussiana truncada entre 0 e 0,15. Na aditiva a média observada foi 0,02997 e o desvio médio do prior foi 0,00178. A comparação sem calibração admite p entre −0,10 e 0,15 para evitar viés de fronteira. O nulo de cada análise usa os mesmos bins limpos, intercepto apenas e p = 0.

| NSIDE | Bins | Medição externa | Meia largura A | Largura / nulo | σ posterior de p₁ | Corr(A,p₁) | Viés / σ_ref | Cobertura aditiva |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
|64|1|Sem|0,02797|1,788|0,01096|0,824|−0,191|72%|
|64|4|Sem|0,01233|1,622|0,00716|0,783|−0,391|56%|
|64|1|Simulada|0,01621|1,036|0,00175|0,229|−0,320|58%|
|64|4|Simulada|0,00799|1,052|0,00172|0,292|−0,538|58%|
|128|1|Sem|0,02102|1,795|0,00831|0,826|−0,459|78,1%|
|128|4|Sem|0,00877|1,634|0,00531|0,785|−0,380|65,6%|
|128|1|Simulada|0,01240|1,059|0,00173|0,293|−0,360|62,5%|
|128|4|Simulada|0,00584|1,089|0,00168|0,374|−0,514|59,4%|

A inclusão de três bins reduziu a incerteza em p₁ em 35–36% sem rótulos. Com rótulos, a maior parte da informação de pureza já vem deles. A meia largura de A caiu 51% e 53%, mas a correlação com p₁ subiu um pouco. A precisão de A cresceu mais que a de p₁. O ganho depende de assumir um único A e razões de intrusão conhecidas. O controle de quatro bins já apresenta viés de −0,402 e −0,356 σ_ref. A aditiva calibrada desloca a média adicionalmente em −0,00125 ± 0,00036 e −0,00096 ± 0,00041. A média ajustada aos próprios dados absorve potência e a covariância por regiões é estimada. Mantive esses desvios no placar. [Todos os critérios](../saidas/c8/resumo_conjunta.csv) · [Por céu](../saidas/c8/conjunta.csv).

## Seleção espectroscópica

Recuperei os quatro mapas de contagem alvo exatamente, pixel a pixel, com `lrg_mask=0`, ao menos duas observações por objeto em cada banda g, r e z e a máscara de pixels de `carregar_tabela`. Conferi a identidade de Z_PHOT_MEDIAN e EBV nos arquivos alinhados. No Sul do bin 1 há 153.259 Z_SPEC entre 0 e 1,48 fora de TRAINING. Ao exigir também a área das exposições de seeing da rodada 3, reproduzi os **153.182**. Nenhum dos quatro bins contém Z_SPEC com |z| < 0,01. [Auditoria](../saidas/c8/auditoria.csv).

Para identificar estrelas uso `ZCATALOG` da amostra Main Dark DR1 Iron, com o bit LRG de DESI_TARGET, cruzamento por TARGETID, COADD_FIBERSTATUS = 0, ZWARN = 0 e SPECTYPE = STAR. Ver [organização dos dados DESI](https://data.desi.lbl.gov/doc/organization/) e [máscaras e flags](https://desidatamodel.readthedocs.io/en/latest/bitmasks.html). A morfologia PSF entra só como variável de seleção. O [artigo de Zhou et al., tabela 2](https://arxiv.org/pdf/2309.06443#page=12) dá uma referência para as ordens de grandeza em Y1, sem entrar na inferência.

Pós-estratifiquei dentro de cada bin em até 288 células por região de imagem, tercil de estrelas, metades de EBV e profundidade z, metades do fluxo de fibra z corrigido e do photo-z, e morfologia PSF ou outra. A taxa da célula recebe dez pseudo-observações com a taxa das regiões reunidas no mesmo estrato. Se também faltar suporte nesse agrupamento, uso a média global da exclusão. Ponderei pelo número de alvos fotométricos. Recalculei a estimativa excluindo cada bloco NSIDE 8 por vez. Para cada quintil de área refiz toda a estimativa no subconjunto. Os erros dos quintis são marginais e não isolam o efeito causal de um mapa.

Como sensibilidade, removi as variáveis dos objetos, incluí avisos de redshift, exigi ZCAT_PRIMARY, usei DELTACHI2 > 15 com TSNR2_LRG > 40 e substituí o critério de estrela por |z| < 0,003 ou pela união das duas definições. Para o prior adotei a maior mudança absoluta entre variantes, o erro por blocos e o piso de 0,0005 em quadratura. É uma escolha conservadora dentro dos cenários testados. A incerteza de transporte para regiões sem observações não é identificável sem hipóteses. Os limites extremos de ZWARN atribuem todas as falhas ora a galáxias, ora a estrelas, somente entre os alvos com fibra boa.

## HMC local

Mantive a verossimilhança de Poisson, prior lognormal, precisão local de dez antecessores, resposta livre a estrelas e definição de A da rodada 4. O transporte propõe p′ pelo próprio prior truncado e desloca simultaneamente a escala por h = p′ − p + ε, com ε gaussiano de desvio 0,004. O termo da proposta de pureza cancela o prior. Incluí o jacobiano e a correção de Metropolis, além da atualização condicional de a. O placar usa quadratura da condicional de amplitude tal como C4. Mantive as referências originais de C4 no nulo. Rodei 48 passos de aquecimento e 224 ou 160 retidos em uma cadeia por céu em 64 ou 128. Essas cadeias locais curtas não substituem a validação de convergência com as cadeias longas da A100.

## Controles de transporte da calibração

Além de simular uma amostra aleatória de dez mil rótulos, defini dois controles. O primeiro conserva os locais com espectros DR1 utilizáveis do bin 1 e sorteia rótulos independentes sob a lei dos mocks. Condicionada à posição, a probabilidade de estrela é pG/(1−p+pG) na aditiva e zero nas outras famílias. O ajuste inverte a soma dessas probabilidades igualando-a à contagem observada, com erro pela influência dos blocos e o termo sistemático da calibração real. Assim o teste preserva a seleção angular. Assume que a seleção não muda a chance de classificação dentro de cada posição e não modela conflitos entre fibras. O segundo usa literalmente o centro e a incerteza medidos no catálogo. Essa comparação detecta o risco de importar uma fração absoluta incompatível com a população simulada.

**Resultados desses controles.** Nos 333.523 locais do bin 1, a fração bruta média de estrelas simuladas foi 3,066%. Depois da correção pela densidade estelar, p₁ ficou em 3,002% com dispersão entre céus de 0,032 p.p. e desvio médio do prior de 0,058 p.p. Na aditiva dos quatro bins a razão de larguras foi 1,011 e 1,020, a correlação A × p caiu para 0,102 e 0,138 e a cobertura ficou em 54% e 68,8%. Os vieses absolutos foram −0,543 e −0,464 σ_ref. As razões de largura de um único bin foram 1,012 e 1,019. [Rótulos simulados](../saidas/c8/rotulos_simulados.csv) · [Resumo pelo desenho DESI](../saidas/c8/resumo_desenho.csv).

**Transportar a fração real aos mocks falha.** Com o prior centrado em 0,138% no HMC dos primeiros oito gêmeos restritos em 64, p caiu de 2,010% para 0,164%, mas ΔA ficou em +0,00464 ± 0,00110. Na aditiva livre dos mesmos oito céus, p ficou em 0,148% e ΔA em −0,05882 ± 0,00156. O prior errado restabeleceu a diluição. No lote completo por momentos a cobertura da aditiva com o prior literal foi **zero** em ambas as resoluções, com um ou quatro bins. Intervalo estreito pode refletir um prior incompatível. [Teste HMC literal](../saidas/c8/literal.csv).

## Como reproduzir

A partir da raiz, com a venv do projeto e as entradas locais da rodada 4. As saídas desta rodada ficam em `saidas/c8`. A biblioteca esparsa de CPU já compilada da rodada 4 é opcional. Em sua ausência usa-se JAX puro. O bloco baixa o arquivo público integral se ainda não existe. Mantive uma única cópia do FITS do DR1 (11,29 GB) em `saidas/c8/cache/dr1.fits`. As partes temporárias foram descartadas após a conferência do hash. Os scripts de amostragem retomam lotes completos. Execute em diretório de saídas novo se mudar as hipóteses.

```bash
mkdir -p saidas/c8/cache
export TMPDIR="$PWD/saidas/c8/cache" XDG_CACHE_HOME="$PWD/saidas/c8/cache"
rodar_c8() { espera-memoria 1800 && taskset -c 0 .venv/bin/python -B "$@"; }
rodar_c8 scripts/c8_preparar.py
rodar_c8 scripts/c8_testes.py
rodar_c8 scripts/c8_mocks.py
rodar_c8 scripts/c8_geometrias.py
rodar_c8 scripts/c8_espectros.py --alvos
if [ ! -f saidas/c8/cache/dr1.fits ]; then
  curl -fSL -C - -o saidas/c8/cache/dr1.fits https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/zcatalog/v1/zpix-main-dark.fits
fi
rodar_c8 scripts/c8_espectros.py
rodar_c8 scripts/c8_pureza.py
rodar_c8 scripts/c8_prior.py
rodar_c8 scripts/c8_conjunta.py
rodar_c8 scripts/c8_desenho.py
for ns in 64 128; do
  rodar_c8 scripts/c8_campo.py --ns "$ns"
  rodar_c8 scripts/c8_reais.py --ns "$ns" --bins 1 2 3 4
done
rodar_c8 scripts/c8_reais.py --bins 1 --forma direta
rodar_c8 scripts/c8_reais.py --bins 1 --forma empirica
rodar_c8 scripts/c8_literal.py
rodar_c8 scripts/c8_resumo.py
rodar_c8 scripts/c8_reais.py
rodar_c8 scripts/c8_figuras.py
rodar_c8 scripts/c8_validar.py
```
