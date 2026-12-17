# Rodada 1 — simulações, dobras e exposições

**Etapa local concluída.** Gerei 50 céus pareados, implementei as três geometrias de validação e processei o catálogo DECam completo. Os 10 testes passaram com `.venv/bin/python -m unittest discover -s tests -v`.

## Correção importante para as dobras regionais

Encontrei **9.357 rótulos divergentes** em `src/dados.py`. A chamada em radianos usa a segunda saída de `hp.Rotator` (longitude) como latitude. A [fronteira DR9](https://www.legacysurvey.org/dr9/description/) exige declinação > 32,375° e latitude galáctica positiva. Usei `_, lat = hp.Rotator(coord=['C','G'])(ra, dec, lonlat=True)` em graus. O Astropy confirmou todos os pixels. Mantive o leitor compartilhado intacto.

Em `saidas/mocks/bin1/geometria.npz`, salvei os rótulos conferidos com essa fronteira e a máscara DES. Para o arquivo aberto como `g`, use `regioes(g['hpix'], g['regiao'])`. As dobras são DECaLS (178.508 pixels), DES (96.259) e Norte (96.570).

## Mocks e validação

`scripts/gerar_mocks.py` e `src/mocks.py` produziram `mock_0000.npz` a `mock_0049.npz` e `meta.json` na mesma pasta. Conferi os 12 arrays por arquivo e reproduzi exatamente a semente 0. A máscara do bin 1 Main LRG tem 371.337 pixels RING em NSIDE 256 e 17.215,48 deg² efetivos.

- CAMB linear de densidade, [Planck 2018](https://arxiv.org/abs/1807.06209), b = 2, [n(z) combinada](https://data.desi.lbl.gov/public/papers/c3/lrg_xcorr_2023/v1/redshift_dist/) suavizada com σ = 0,02 para estabilizar a spline. A projeção de Limber independente diferiu até 1,1% em nove multipolos entre 50 e 767.
- Inverti ξ gaussiana = log(1 + ξ alvo) por quadratura para preservar o espectro lognormal. Com janela de disco de área equivalente, o erro teórico máximo foi 0,253% em ℓ de 2 a 767. Usei fNL = 0 e testei ±30 na semente 0. A opção aproxima Δb(ℓ) no z médio 0,470, sem bispectro primordial.
- Os pares compartilham δ e ruído por desbaste e superposição de Poisson. Ajustei a linear nos 16 mapas. As demais injeções são sintéticas, com limiar e interação em z mais poeira, halo Gaia de σ = 1°, degrau de 6% e estrelas espúrias de 3%. Na aditiva, λ/(n̄ f_pix) = 0,97(1+δ) + 0,03 S/⟨S⟩. **F_aditiva representa δ = 0** e seu inverso não recupera o contraste original.

| Verificação | Resultado |
|---|---|
| Objetos por pixel cheio | 4,30975 simulados para alvo 4,30951 |
| Erro máximo da média de F ponderada por área | 3,9 × 10⁻¹⁰ |
| Raiz do erro quadrático médio nos decis dos 16 mapas | 0,00091 a 0,00095 nas cinco famílias |
| [Pseudo-Cℓ limpo](../saidas/figuras/mocks/cl_limpo.png) / teoria por [banda](../saidas/figuras/mocks/bandas.csv) | 0,988 a 1,020 em ℓ de 65 a 500. Em 2–4 e 5–9, 1,094 e 0,930 |

Subtraí o ruído e usei Σ f_pix²/N_céu = 0,37447. A faixa de ℓ para inferência de fNL segue em aberto até validar o acoplamento de modos. Os cinco painéis de densidade estão em `saidas/figuras/mocks/`.

## Dobras e exposições

`src/dobras.py` oferece `aleatorias`, `regioes` e `blocos` equilibrados por tamanho, profundidade z e E(B−V). Testei pais 4, 8 e 16. Com `d, ex = blocos(hpix, 8, 5, 42, faixa=1)`, cada teste teve 74.134 a 74.402 pixels. O treino `(d != j) & ~ex[j]` reteve apenas 35.229 a 49.901 pixels. Convém igualar tamanhos ao comparar faixas.

`scripts/montar_exposicoes.py` e `src/exposicoes.py` leram 6.388.340 CCDs em lotes. Exigi o centro HEALPix no quadrilátero esférico, ignorando máscaras internas e cobertura parcial. O teste com `healpy.query_polygon` coincidiu em 12.264 CCDs, incluindo os 2.467 sem cantos reconstruídos por WCS linear.

- Em `saidas/exposicoes/`, `csr.npz` indexa `ccds.npy` por `idx[ptr[i]:ptr[i+1]]`. São 5.058.309 associações, 4.914.345 CCDs e 99.771 exposições distintas. Unidades em `meta.json`.
- `resumos.npz` traz contagens, fração [rejeitada pelo DR9](https://www.legacysurvey.org/dr9/bitmasks/#ccd-cuts) (inclui corte de profundidade), quantis 10/50/90 de seeing e profundidade e dispersão do MJD por banda. Estatísticas usam visitas aceitas, com NaN para ausências. Recalculei 500 resumos por banda.
- Recomendo começar pelo Sul, com cobertura em 274.712 de 274.767 pixels e correlação de Spearman de 0,897 a 0,905 entre visitas aceitas e NOBS. Só 5.028 de 96.570 pixels do Norte têm DECam.

## Colab

Resta gerar 1.500 sementes novas, separadas das 50 de desenvolvimento. Reserve cerca de 10 GB. Repetir o comando retoma o lote na mesma configuração.

```bash
python scripts/gerar_mocks.py --inicio 50 --quantidade 1500 --b 2 --fnl 0 \
  --saida saidas/mocks/bin1_colab --figuras saidas/figuras/mocks/colab
```
