# Passagem ao Codex, rodada 1: simulações, dobras e exposições

Responda e escreva em português. Você trabalha em paralelo com uma sessão do Claude no mesmo projeto. **Não edite arquivos fora das pastas indicadas como suas** (lista no fim).

## O projeto

Estamos testando métodos para mitigar **sistemáticas de imageamento** em mapas HEALPix de contagem de galáxias, a pedido de um físico que depois aplicará isso aos dados dele. Por enquanto usamos dados públicos do DESI. O plano completo e a sua crítica anterior estão em:

- `~/.cache/sistematicas-healpix/PESQUISA-ABORDAGENS.md` (plano e prazos);
- `~/.cache/sistematicas-healpix/RESPOSTA-CODEX.md` (o seu parecer anterior, gpt-6.3-astra: as suas críticas foram aceitas, em especial sobre mocks pareados, as três geometrias de validação, o GAM como referência e o teste de população);
- `~/.cache/sistematicas-healpix/rezaie2020.txt` (paper de referência).

Modelo de trabalho: $\lambda_i = \bar n\, f_{\mathrm{pix},i}\,(1+\delta_i)\,F(s_i)$, com contagens Poisson. Métodos estimam $\hat F$; o peso é $1/\hat F$.

## Ambiente

- Projeto: `~/repo/Active/sistematicas-healpix/` (git local; **você não consegue escrever em `.git`**, o Claude faz os commits).
- Python: `~/repo/Active/sistematicas-healpix/.venv/bin/python` (3.12) com numpy, scipy, pandas, astropy, healpy, fitsio, scikit-learn, lightgbm, pygam, matplotlib, glass, camb, jax, torch (CPU), pyarrow. **NaMaster não está instalado** (falta GSL); para C_ℓ use `healpy.anafast` sobre o mapa mascarado (pseudo-C_ℓ), sempre com a mesma máscara entre dados e mocks.
- Dados (link `dados/` → `~/.cache/sistematicas-healpix/dados/`):
  - `dados/lrg_xcorr/` — pacote público DESI LRG (Zhou et al. 2023). Leia os `README.txt`. O principal é `misc/imaging_systematics_maps_and_weights_256.fits` (nside 256, RING): densidade por bin, `FRACAREA`, `n_randoms`, mapas de imageamento do DR9, pesos lineares. n(z) em `redshift_dist/`. Pode ainda estar baixando quando você começar; espere o arquivo existir.
  - `dados/zenodo_rezaie2023/` — mapas preditos pela rede (`dnnp_*`) e linear (`linp_*`) de Rezaie et al. 2023, nside 256.
  - `dados/ccds/ccds-annotated-decam-dr9.fits.gz` — tabela por CCD/exposição do Legacy Survey DR9 (pode ainda estar baixando).
- **Máquina:** 12 núcleos, 15 GB de RAM, sem GPU. Não use `/tmp` (é RAM): saídas em `saidas/` do projeto ou em `~/.cache/sistematicas-healpix/`. Prefixe processos pesados com `espera-memoria` se existir no PATH. Nada pesado demais: o que exigir horas de CPU ou GPU fica preparado como script para rodar no Colab (o Claude dispara via `colab` CLI); deixe claro no relatório o que ficou para o Colab.

## Contrato de dados com o Claude

O Claude escreve `src/dados.py` com `carregar_tabela(bin=1, nside=256)`, que devolve um dicionário com: `hpix` (índices RING dos pixels válidos), `n` (contagens inteiras estimadas), `fpix` (FRACAREA), `s` (matriz N×K dos mapas), `nomes` (K nomes), `nside`, `area_pix_deg2`. Até ele existir, leia o FITS direto, mas **mantenha esse formato** nas suas funções (recebam `hpix`, `fpix`, `s` etc. como arrays).

## As suas tarefas, em ordem

### 1. Mocks pareados — `src/mocks.py` + `scripts/gerar_mocks.py`
- C_ℓ teórico com CAMB (cosmologia Planck 2018) para o bin 1 de LRG, usando a n(z) de `redshift_dist/` e um viés linear constante ajustável (comece com b ≈ 2; deixe parâmetro).
- Campo lognormal em nside 256 (GLASS ou implementação própria lognormal no harmônico, documente a escolha), com opção de $f_{\rm NL}$ local via viés dependente de escala $\Delta b(\ell)$ (pode ser aproximado; documente).
- Amostragem de Poisson com $\bar n f_{\rm pix}$ na **mesma máscara** dos dados.
- Para cada semente, gerar a versão **limpa** e versões **contaminadas** compartilhando a mesma δ (mocks pareados, como você propôs). Famílias de contaminação $F_{\rm verd}(s)$:
  1. linear ajustada aos dados (regressão de $t_i$ nos mapas);
  2. não linear: limiar suave em profundidade, exponencial em E(B−V), interação seeing × profundidade;
  3. não local: halo em torno de estrelas (use o mapa de densidade estelar do pacote, suavizado com um kernel de ~1°);
  4. degrau de calibração entre as regiões norte/sul do DR9;
  5. aditiva: estrelas espúrias proporcionais à densidade estelar.
- Normalizar cada F para média 1 ponderada por $f_{\rm pix}$.
- Formato de saída: um `.npz` por semente em `saidas/mocks/bin1/` com `n_limpo`, `n_<familia>` (int32, só pixels válidos), `delta`, `F_<familia>`; e um `meta.json`. Comece com **50 sementes** localmente para validar; deixe o script pronto para gerar 1.500 no Colab.
- Validação mínima: C_ℓ médio dos mocks limpos contra o teórico (com o efeito da máscara aproximado por $f_{\rm sky}$), e densidade média contra cada mapa nos contaminados. Figuras em `saidas/figuras/mocks/`.

### 2. Dobras — `src/dobras.py`
Funções que devolvem, para os pixels válidos, um vetor de dobra (0..k−1) e, opcionalmente, uma máscara de exclusão:
- `aleatorias(hpix, k, semente)`;
- `blocos(hpix, nside_pai, k, semente, faixa=0)`: pixels agrupados pelo pai de nside baixo (4, 8, 16), blocos sorteados em k dobras equilibrando a distribuição de profundidade e E(B−V); `faixa` = número de anéis de pixels-pai vizinhos excluídos do treino em volta do teste;
- `regioes(hpix, rotulo_regiao)`: uma região inteira retida por dobra (norte, sul-DECaLS, DES).
Teste unitário simples em `tests/test_dobras.py`.

### 3. Exposições — `src/exposicoes.py` + `scripts/montar_exposicoes.py`
A partir de `ccds-annotated-decam-dr9.fits.gz`: para cada pixel de nside 256 do footprint, a lista das exposições/CCDs que o cobrem (use o retângulo/centro do CCD; aproximação documentada), com banda, seeing (fwhm), céu, ponto zero, tempo de exposição, airmass, MJD e profundidade. Saída compacta (CSR: `ptr`, `idx` e tabela de exposições) em `saidas/exposicoes/`. Também resumos por pixel que o Claude pode usar como mapas novos: quantis de seeing e profundidade por banda, número de exposições, fração de exposições ruins, dispersão do MJD. Se for pesado demais para 15 GB, processe por faixas de declinação.

## Entrega

- Relatório curto em `codex/RELATORIO-CODEX-1.md`: o que fez, decisões, o que validou (com números), o que ficou para o Colab, dúvidas.
- **As suas pastas:** `src/mocks.py`, `src/dobras.py`, `src/exposicoes.py`, `scripts/gerar_mocks.py`, `scripts/montar_exposicoes.py`, `tests/`, `saidas/mocks/`, `saidas/exposicoes/`, `saidas/figuras/mocks/`, `codex/`. Não mexa em `src/dados.py`, `src/espectro.py`, `src/metodos/`, `notas/`.
- Se discordar de algo neste pedido, diga no relatório com argumentos e siga a sua melhor alternativa.
