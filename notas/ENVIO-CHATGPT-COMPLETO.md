Estou ajudando um amigo físico a mitigar sistemáticas de imageamento em mapas HEALPix de um survey de galáxias. Duas IAs (Claude e Codex) já montaram um plano e começaram a executá-lo; o dossiê abaixo traz o contexto, o paper de referência, os métodos, as críticas de uma à outra e os dados públicos que usaremos para validar.

Quero uma revisão crítica e independente, não uma concordância educada. Leia tudo e responda às 9 perguntas da seção 9, em português, em seções numeradas. Discorde sempre que tiver argumento, aponte erros de física ou de estatística e marque quando não tiver certeza de uma referência.

Um resultado que chegou depois do dossiê, para você levar em conta: nos dados públicos de LRG do DESI (bin 1, nside 256, 16 mapas), um boosting com perda de Poisson validado em pixels aleatórios derrubou o χ² de densidade contra os mapas de 3.808 para 21 (128 bins, ou seja, abaixo do ruído) e reduziu em 8% o C_ℓ em ℓ = 80–130. Com dobras por blocos de céu de nside 8, o χ² ficou em 675 e o C_ℓ em ℓ = 80–130 não mudou. Ainda não testamos isso em mocks. Como você interpreta, e que teste decidiria?

=== DOSSIÊ ===

# Mitigação de sistemáticas de imageamento em mapas HEALPix com redes neurais: dossiê para revisão crítica

**Para:** ChatGPT (modelo Astra 6.3)
**Pedido:** leia tudo, avalie com rigor e responda às perguntas da seção 9. Discorde quando tiver argumentos; o valor deste dossiê está no confronto entre avaliações. Dois modelos já opinaram (Claude, que escreveu este documento, e Codex, gpt-6.3-astra), e as divergências entre eles estão marcadas.

---

## 1. Contexto

Um físico está analisando dados de um levantamento (survey) cosmológico de galáxias: mapas HEALPix com a contagem de galáxias por pixel e mapas das condições de observação. Ele quer **mitigar os efeitos sistemáticos de imageamento**, isto é, flutuações espúrias de densidade causadas por extinção galáctica, densidade estelar, seeing, profundidade, brilho do céu, calibração etc. A pergunta inicial dele foi se uma **LSTM** traria ganho sobre a rede usada no paper de referência.

**Ainda não sabemos** detalhes do survey dele: qual é, o nside, quais mapas de sistemática existem, se há dados por exposição, se há catálogo com cor e magnitude, se há bins de redshift e qual é o objetivo final (BAO, f_NL, C_ℓ completo). Por isso estamos montando e validando todo o pipeline com **dados públicos do DESI** primeiro.

## 2. O paper de referência

Rezaie, Seo, Ross & Bunescu 2020, MNRAS 495, 1613, *"Improving galaxy clustering measurements with deep learning: analysis of the DECaLS DR7 data"* (arXiv:1907.11355).

- **Modelo multiplicativo:** $n^{o}_i = \bar n\, f_{{\rm pix},i}\,(1+\delta_i)\,F(s_i)$. O alvo da regressão é $t_i = n^o_i/(f_{\rm pix}\bar n) = (1+\delta_i)F(s_i)$; na média sobre muitos pixels com os mesmos atributos, δ some e sobra F. O peso de cada pixel é $w_i = 1/\hat F_i$.
- **Rede:** feedforward totalmente conectada, pequena (0 a 4 camadas ocultas, 40 neurônios no total), ReLU, perda MSE ponderada por $f_{\rm pix}$ com L2, Adam, early stopping. **Não é RNN.**
- **Validação:** k-fold com 5 grupos **de pixels aleatórios** (60/20/20), permutados para que cada pixel receba previsão de um modelo que não o viu; mediana de 10 inicializações por partição; eliminação para trás de features (com um modelo linear dentro de cada partição).
- **Dados:** ELGs no estilo eBOSS do DECaLS DR7, nside 256, 18 mapas de imageamento.
- **Testes:** 100 mocks lognormais nulos e 100 contaminados (contaminação linear em 10 mapas).
- **Resultado:** a rede remove mais clustering espúrio em grandes escalas que as regressões linear e quadrática e protege melhor o sinal nos mocks nulos (graças à seleção de features). No DR7 sobra resíduo: χ² de 767 contra cerca de 487 esperado no teste de densidade média contra os mapas, dominado por depth-g, skymag-g/z e MJD-z; um corte mais rígido em depth-g limpa, mas custa 9% dos dados.

## 3. O que aconteceu depois na literatura (resumo da nossa pesquisa)

| Linha | Referência | Situação |
|---|---|---|
| NN com perda de Poisson + ensemble | Rezaie et al. 2021, eBOSS DR16 QSO (arXiv:2106.13724) | Passa nos testes nulos; admitem remover um pouco de potência cosmológica |
| NN para f_NL | Rezaie et al. 2023, LRG do DESI imaging (arXiv:2307.01753) | Regredir em 9 mapas **mais que dobra a incerteza de f_NL** em relação a 3 mapas; os autores pedem métodos que evitem overcorrection |
| NN padrão do DESI | DESI DR1/DR2 ELG (arXiv:2411.12024, arXiv:2606.18581) | SYSNet é o fiducial; híbrido com injeção de fontes (Obiwan); pesos por subamostra ajudam em ~10% dos casos |
| Random forest | Chaussidon et al. 2022 (regressis) | Usado no DESI; pode sobreajustar |
| Comparação de métodos lineares | Weaverdyck & Huterer 2021 (arXiv:2007.14499); DES Y3 (arXiv:2105.13540) | ElasticNet, ISD, mode projection |
| Inferência conjunta aditiva + multiplicativa | Berlfein, Mandelbaum, Dodelson & Schafer 2024 (arXiv:2401.12293) | Linear em templates; viés < 0,1σ nos testes |
| Overcorrection em quasares do DR1 | arXiv:2411.17623, arXiv:2512.17865 | As duas versões de ML (SYSNet e RF) corrigem demais nos testes |
| CNN esférica | DeepSphere (arXiv:1810.12186) | **Não encontramos aplicação a sistemáticas de imageamento** |
| Cross com lente do CMB | DESI LRG × Planck (arXiv:2412.10279) | Prática corrente para f_NL |

**Lacunas que vemos:** (1) a overcorrection é o gargalo declarado; (2) todos os métodos tratam o pixel isoladamente: nenhum usa vizinhança no céu nem dados por exposição; (3) a inferência conjunta existe só na versão linear.

## 4. Sobre a LSTM

**Veredito do Claude e do Codex (concordam):** sobre os pixels, não. Não há sequência com sentido físico; a ordenação RING/NESTED é uma indexação. A LSTM só faz sentido como **ablação de um modelo por exposição**: cada pixel é coberto por várias exposições (seeing, céu, profundidade, data), e o mapa usado hoje é a média delas. O modelo natural para isso é de **conjunto** (Deep Sets / Set Transformer, invariante à ordem). A LSTM, com as exposições em ordem de data, só vence se houver memória física real (deriva de calibração), e o ganho deve sumir quando se embaralha a ordem.

## 5. Os métodos que planejamos comparar

Referência de comparação: **C**. O que muda em cada método está descrito como fluxo.

**0. Infraestrutura comum (~6 dias).** Mapas HEALPix → máscara (f_pix > 0,2, mapas completos) → $t_i$ e mapas padronizados → **mocks** (lognormais, nulos e contaminados com F conhecido) → estimador de C_ℓ (pseudo-C_ℓ) → painel (densidade média contra cada mapa, χ² contra os nulos, cross com os mapas, viés em C_ℓ e f_NL).

**A. Linear, quadrática e ElasticNet (1 dia).** $F=1+\sum a_k s_k(+b_k s_k^2)$, mínimos quadrados ou L1+L2. Pouca remoção de sinal, mas não vê limiares nem interações.

**A′. Modelo aditivo, GAM (2 dias), proposto pelo Codex.** $\log\lambda_i=\log A_i+\log\bar n+\sum_k f_k(s_{ik})+\sum_{(j,k)\in\mathcal I}f_{jk}$, com splines penalizadas, Poisson e poucas interações fisicamente motivadas. Curvas inspecionáveis e extrapolação visível.

**B. Random forest / boosting (1 dia).** Árvores sobre os mapas, possivelmente LightGBM com objetivo Poisson e monotonicidade.

**C. Rede com perda de Poisson (2–3 dias), a referência.** MLP com saída softplus; $\mathcal L=\sum_i[\lambda_i-n_i\ln\lambda_i]$, $\lambda_i=\bar n f_{{\rm pix},i}F_\theta(s_i)$; k-fold 5; seleção de mapas; ensemble.

**D. Validação blocada no céu (2 dias).** Mesma rede, mas as dobras são regiões contíguas (pixels-pai de nside 4–16), com faixa de exclusão. Hipótese: as dobras aleatórias deixam treino e teste compartilharem δ, o que favorece a overcorrection.

**E. Rede em grafo sobre o HEALPix (2–3 semanas).** DeepSphere (Chebyshev, K=5, 3–4 camadas, campo receptivo de 1–2°) sobre os mapas de sistemática, mais canais de vizinhança (estrelas Gaia, bordas de exposição). A rede não recebe a contagem como entrada, mas é treinada contra ela.

**F. Modelo por exposição (3–4 semanas).** $F=\rho\big(\sum_j\varphi(e_j),s^{\rm fixo}\big)$ sobre o conjunto das exposições de cada pixel; LSTM como ablação.

**G. Inferência conjunta do campo (5–8 semanas, risco alto).** $p(\delta,\phi,\theta\mid n)\propto\prod_i{\rm Pois}\big(n_i\mid\bar n f_{\rm pix}(1+\delta_i)F_\phi(s_i)\big)\,\mathcal N(\delta\mid0,C_\ell(\theta))\,p(\phi)\,p(\theta)$, com VI ou HMC em JAX. Critério de parada: se em 4 semanas não superar C + I nos mocks, parar.

**H. Treino em simulações (2–3 semanas).** Milhares de mocks, cada um com seu δ e um F sorteado de uma família (lineares, limiares, halos, saltos de calibração); rede supervisionada com o F verdadeiro; depois adaptação aos dados.

**I. Função de transferência (1 semana).** O pipeline inteiro (treino incluso) é rodado em cada mock; estima-se a resposta $E[\hat C_b]\simeq m_b^{(0)}+\sum_{b'}R_{bb'}(C_{b'}-C^{(0)}_{b'})$, que transforma a teoria em vez de dividir os dados.

**J. Destilação simbólica (3–5 dias).** PySR sobre $(s,\hat F(s))$ para obter uma fórmula curta.

**K. Teste com lente do CMB (1 semana).** $C_\ell^{g\kappa}$ com κ do Planck PR4/ACT DR6; consistência entre o viés do auto e o do cross por ℓ.

**L. Teste de mudança de população (1–2 semanas), proposto pelo Codex.** O imageamento pode mudar a composição da amostra (não só a quantidade): $b_{\rm ef}=\sum_c f_c(s)\,b_c$. Com duas classes de viés 1 e 2, passar a fração da segunda de 20% para 60% muda a potência local por um fator de ~1,78 com a mesma contagem. Teste: distribuições de cor, magnitude e n(z), e amplitude de clustering por quantil de profundidade e seeing, contra mocks com a mesma geometria.

### Ganhos supostos (hipóteses do Claude, revistas após o Codex; relativas a C; negativo = melhor)

| Método | Sistemática que sobra | Viés por remover sinal | Incerteza de f_NL |
|---|---|---|---|
| A | +30% a +70% | −40% a −20% | −30% a −10% |
| A′ | −5% a +15% | −25% a −5% | −20% a −5% |
| B | −10% a +10% | 0 a +20% | 0 a +15% |
| D | 0 a +15% | −30% a −10% | −20% a −5% |
| E | −30% a 0 | 0 a +30% | −5% a +20% |
| F | −50% a −20% | 0 a +10% | −20% a −5% |
| G | −20% a +10% | −50% a +20% | −40% a +10% |
| H | −20% a −5% | −25% a −10% | −15% a −5% |
| I | 0 | −90% a −50% | 0 a +10% |
| J | 0 a +10% | −15% a −5% | −10% a 0 |

## 6. As críticas do Codex que já aceitamos

1. O paper **já usava** L2 e a mediana de 10 inicializações: o ensemble não é novidade.
2. **Inferência conjunta degenerada:** trocar $F\to Fe^{h(s)}$ e $(1+\delta)\to(1+\delta)e^{-h(s)}$ preserva a intensidade. Pôr prior só em δ pode **baratear** empurrar sinal para F. Fixar no prior o espectro que se quer medir pode impor a resposta. Sugestão: começar pelo caso gaussiano linear $y=\delta+X\beta+\epsilon$, em que marginalizar β soma $X\Lambda X^T$ à covariância.
3. **A rede em grafo ainda vaza δ:** treinada contra n, ela pode usar padrões de vizinhança para identificar regiões. Em nside 256 (13,7′ por pixel) não se recupera a geometria de PSF abaixo do pixel. Antes de usá-la, testar filtros físicos (perfis radiais em torno de estrelas por magnitude, médias em anéis, gradientes).
4. **Validação blocada:** é uma boa hipótese, mas o diagnóstico é prematuro. A rede tabular só explora correlação espacial através de mapas que acompanham os mesmos modos; blocos criam extrapolação e degraus. Fazer **três geometrias:** pixels aleatórios, blocos pequenos espalhados, regiões ou campanhas inteiras retidas. Para um operador linear fixo, $S_{\rm corr}=(I-H)S(I-H)^T$: os termos cruzados suprimem sinal e $HSH^T$ acrescenta potência.
5. **Mocks pareados:** a mesma δ limpa e contaminada; decompor $\hat C_b[M(D)]-\hat C_b[L]$ em "efeito no céu limpo" + "efeito de contaminar e reajustar", para ver cancelamentos; usar um **oráculo** (F verdadeiro) como limite.
6. **Número de mocks:** com 100, a semilargura de 95% do viés médio é de ~0,2σ; para 0,05σ são precisos ~1.500 céus.
7. A lente do CMB **não repõe** sinal removido e tem primeiros planos próprios (tSZ).
8. **Critérios congelados antes de abrir os dados:** aceitar se o limite superior de 95% do |viés| for < 0,2σ_ref nos nulos e em cada família; ficar com o mais simples salvo ganho ≥ 10% no erro quadrático médio do parâmetro; se "só máscara" passar, parar nela.
9. Rezaie et al. 2024 acharam perda de potência que depende do f_NL injetado: a transferência não é constante.

**Onde Claude e Codex ainda divergem:** o Codex adiaria a rede em grafo (E) e põe a regressão simbólica (J) por último. O Claude concorda com a ordem, mas mantém E como aposta condicionada aos filtros físicos, por ser a lacuna mais clara na literatura. O Codex é mais cético sobre G; o Claude acha que a versão linear de G vale como resultado próprio.

## 7. Dados públicos que vamos usar para validar

1. **DESI LRG, pacote de cross-correlação** (Zhou et al. 2023, arXiv:2309.06443), `data.desi.lbl.gov/public/papers/c3/lrg_xcorr_2023/v1/`: tabela por pixel em nside 128/256 com densidade por bin fotométrico, fração de área, randoms, todos os mapas de imageamento do DR9 e pesos lineares; mapa de estrelas do Gaia; n(z) de 4 bins; C_ℓ medidos; script de pesos.
2. **Zenodo 11115914** (Rezaie et al. 2023): mapas de densidade previstos pela rede e pela regressão linear em nside 256, para conferir a nossa reprodução de C.
3. **DESI DR1 LSS v1.5**: catálogos com os pesos WEIGHT_SN (rede), WEIGHT_RF (floresta) e WEIGHT_IMLIN (linear).
4. **Legacy Survey DR9 `ccds-annotated`**: uma linha por CCD de cada exposição (seeing, céu, ponto zero, data, profundidade), o que viabiliza o método F.
5. **Ferramentas:** GLASS (mocks lognormais em HEALPix), sys-mapping (regressão + mocks), SYSNet (código do paper), CAMB.

## 8. Como o trabalho está dividido agora

- **Claude:** leitura dos dados (`carregar_tabela`), estimador de C_ℓ e painel de métricas, métodos A, A′, B, C, e reprodução dos pesos públicos.
- **Codex (sessão paralela):** mocks pareados com 5 famílias de contaminação (linear ajustada, não linear, halo não local em torno de estrelas, degrau de calibração norte/sul, aditiva estelar), as três geometrias de dobras e a tabela por exposição a partir do `ccds-annotated`.
- **Colab:** o que for pesado (≥ 1.500 mocks com retreino, rede em grafo, inferência conjunta, NaMaster).
- **Máquina local:** 12 núcleos, 15 GB, sem GPU.

## 9. O que pedimos a você

Responda em português, em seções numeradas, sendo direto.

1. **Erros e lacunas:** o que está errado, exagerado ou faltando no plano das seções 4 a 8? Inclua erros de física ou de estatística.
2. **Desempate:** nas divergências da seção 6 (rede em grafo, inferência conjunta, regressão simbólica), com quem você fica e por quê?
3. **Ganhos supostos:** a tabela da seção 5 é razoável? Reescreva as linhas de que discordar, com a sua justificativa.
4. **Ordem de execução:** dada uma pessoa com Claude e Codex como ajudantes e cerca de 3 meses, qual sequência você faria? O que cortaria?
5. **Desenho dos mocks:** as 5 famílias de contaminação bastam? Que família "malvada" você acrescentaria, para que um método só passe se for realmente bom?
6. **Critérios de sucesso:** os critérios do item 8 da seção 6 são bons? Proponha os seus, com números.
7. **A ideia mais ambiciosa que você defenderia:** algo que não esteja na lista, com o fluxo, o risco e um teste que a refutaria rapidamente.
8. **Literatura:** referências relevantes de 2023 a 2026 que não citamos. Marque quando não tiver certeza da referência.
9. **Perguntas ao físico:** que informação sobre os dados dele mudaria o plano mais do que qualquer outra?
