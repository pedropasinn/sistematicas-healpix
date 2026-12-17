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
