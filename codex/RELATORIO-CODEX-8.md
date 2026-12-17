# Rodada 8 · Calibração da pureza e inferência conjunta

## Auditoria inicial

O catálogo principal contém TARGETID, posições, seleção e photo-z. O Z_SPEC está no arquivo auxiliar alinhado `more/dr9_lrg_pz.fits`. Nas 12.392.209 linhas, só há −99 e redshifts positivos acima de 0,01. Não há SPECTYPE nem ZWARN. A fração nula de redshifts próximos de zero nesse arquivo é consequência do suporte da amostra. Ela não mede a pureza. Estou obtendo [zpix-main-dark do DESI DR1](https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/zcatalog/v1/) para cruzamento direto por TARGETID.

A fração de 3% dos mocks é sintética. Vou separar o teste de transportar literalmente a calibração real do teste de reproduzir o procedimento de medição com espectros simulados. Assim o prior dos céus artificiais tem uma observação independente, com ruído, e pode errar.

## A100 pronta para execução por Claude

[Pacote autônomo de 82 MiB](../saidas/c8/c8_a100.zip), SHA256 `dc8bef9341c07106bfc24d79c1a6201e20b47a06536d6aa1c33f459f7b992b27`. Subir apenas o ZIP, descompactar na raiz de trabalho, usar o JAX CUDA do Colab. A saída precisa estar no armazenamento persistente. Exemplo após montar Drive:

```bash
unzip -o c8_a100.zip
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
