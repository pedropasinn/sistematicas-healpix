# Rodada 4 · A variância distingue intrusos, mas a pureza ainda custa precisão

**Resultado parcial.** A inferência de campo recuperou quase toda a potência perdida na aditiva. Em NSIDE 64, o controle que só remove a média verdadeira deu deslocamento pareado de −0,05880 em A. A inferência conjunta deu −0,00161 ± 0,00130. Em 128 o ajuste conjunto deu −0,00202 ± 0,00176. **Nenhuma resolução passou nos três critérios congelados.** A largura do intervalo na aditiva cresceu 21,8% e 32,9%.

**A variância distingue as populações, mas a restrição sobre F pode produzir uma detecção falsa.** Num controle sem intrusos em que a completude seguia o mapa estelar, o modelo principal inferiu 2,01% de intrusos e deslocou A em +0,0434. Eu usaria a versão com resposta estelar nas duas populações e calibração independente da pureza antes de aplicar o método a dados reais.

[Critérios por família](../saidas/c4/criterios.png) · [Teste de identificação](../saidas/c4/gemeos.png) · [Resumo numérico](../saidas/c4/resumo.csv) · [Ajustes por céu](../saidas/c4/ceus.csv)

## 1. Teste principal

Ajustei separadamente cada versão de 50 céus locais em NSIDE 64 (0–49, 23.838 pais) e de 32 em NSIDE 128 (0–31, 93.802 pais). As duas resoluções compartilham céus. Mantive pais parciais e conservei as contagens. O ajuste usa apenas a contagem da versão analisada, as áreas, os mapas, o espectro fiducial e a escala de densidade do bin. A normalização de galáxias é livre. Usei o pareamento, δ verdadeiro e F verdadeiro apenas nos controles e na avaliação. Não usei sementes do Colab nem recalibrei resultados com a verdade.

A amplitude injetada é 1. σ_ref é a dispersão amostral de Â no limpo sem mitigação, 0,01563 em 64 e 0,01063 em 128. Os limites por família são |viés| < 0,2 σ_ref, cobertura de 55% a 80% e razão de meias larguras médias < 1,20. A referência fixa p = 0 e F = 1. No modelo principal, a completude depende de profundidade, seeing e poeira. Somente os intrusos respondem diretamente ao mapa estelar. **Essa exclusão é informação física assumida.**

| NSIDE | Versão | Â médio | Viés / σ_ref | Cobertura de 68% | Largura / ref. | ΔA pareado ± EP |
|---:|---|---:|---:|---:|---:|---:|
| 64 | Referência | 0,99657 | −0,220 | 50% | 1,000 | — |
| 64 | Limpa | 0,99653 | −0,222 | 54% | 1,009 | −0,00004 ± 0,00027 |
| 64 | Não linear | 0,99673 | −0,209 | 56% | 1,006 | +0,00016 ± 0,00040 |
| 64 | Aditiva | 0,99496 | −0,323 | 58% | 1,218 | −0,00161 ± 0,00130 |
| 128 | Referência | 0,99635 | −0,343 | 53,1% | 1,000 | — |
| 128 | Limpa | 0,99700 | −0,282 | 59,4% | 1,076 | +0,00065 ± 0,00058 |
| 128 | Não linear | 0,99704 | −0,279 | 65,6% | 1,069 | +0,00069 ± 0,00067 |
| 128 | Aditiva | 0,99433 | −0,533 | 68,8% | 1,329 | −0,00202 ± 0,00176 |

**Resposta à injeção e viés absoluto são diferentes.** Na aditiva em 64, a diferença com a referência equivale a −0,103 σ_ref e o viés absoluto a −0,323 σ_ref. A referência já cai abaixo de 1. Os erros padrão do viés absoluto na aditiva são 0,173 e 0,222 σ_ref. A razão de larguras tem intervalo bootstrap pareado de 95% [1,188, 1,249] em 64 e [1,232, 1,430] em 128. A cobertura de 58% corresponde a 29/50 com intervalo binomial exato de 95% [43%, 72%]. Os limiares foram aplicados aos pontos, sem arredondamento. A incerteza impede concluir que todo desvio observado persista em novos céus.

A fração estelar efetiva média foi **2,945% e 2,920%** para injeção de 3%. Nos limpos ficou em 0,021% e 0,026%. A correlação média entre campo reconstruído e δ na aditiva atingiu 0,878 e 0,818. Na não linear, o erro quadrático médio em raiz de F normalizado por área foi 0,66% e 0,57%. A maior resolução tem menos objetos por pixel. A média posterior de δ sofre encolhimento e seu autoespectro subestima a potência. A é inferida na distribuição conjunta.

O intervalo central de 68% para o próprio coeficiente p incluiu 0,03 em 36/50 e 22/32 céus aditivos. A meia largura média foi de 0,43 e 0,38 ponto percentual. Perto de p = 0,03, manter A(1−p)² fixo requer ΔA ≈ 2,06 Δp. Essa incerteza em p já corresponde a cerca de 0,009 e 0,008 em A, respectivamente. O peso relativo cresce em 128 porque a incerteza da referência diminui mais rápido.

## 2. O que identifica a população

Se μ = M + pG e y = n/e, com M a contribuição média das galáxias e V a variância de referência do contraste, então

    E[y] = μ
    E[(y−μ)² − n/e²] = Var(δ) (μ−pG)² ≈ A V (μ−pG)².

O primeiro momento permite trocar p por uma alteração de M. O segundo depende só da população que segue δ. A raiz do segundo momento normalizado por V μ² varia como √A (1−pG/μ). Se G/μ for constante, só o produto é identificável por essa estatística. Se a amplitude de clustering também depender livremente dos mapas, ela pode imitar a diluição. O prior espacial, a independência dos mapas e a pequena base para F são essenciais.

**Controle com a mesma média.** Gerei um gêmeo multiplicativo puro com F = 0,97 + 0,03 G, usando o mesmo δ e ruído pareado com o limpo. Ajustei a tendência total com o termo estelar livre e estimei p pelo segundo momento fatorial, sem prior sobre p ou A, permitindo p estimado negativo. A diferença aditiva menos gêmeo, em pontos percentuais, foi

| NSIDE | Coeficiente estelar na média | p pela variância | Dispersão de p em um céu aditivo |
|---:|---:|---:|---:|
| 64 | 0,011 ± 0,012 | **2,942 ± 0,041** | 1,18 |
| 128 | 0,017 ± 0,012 | **2,981 ± 0,034** | 0,84 |

Os erros padrão aproveitam o pareamento. A dispersão da última coluna mostra a dificuldade em um único céu. O teste distingue mecanismos sem a hipótese de exclusão do modelo restrito. É um diagnóstico por momentos, separado do HMC. [Valores por céu em 64](../saidas/c4/gemeos64.csv) e [128](../saidas/c4/gemeos128.csv).

**Controle de potência.** Apliquei D ao contraste, subtraí o termo de Poisson e usei o traço calculado com a covariância dos pares de filhos. Em 64, retirar só a média estelar verdadeira deixou ΔA = −0,05880 ± 0,00058. Dividir ainda por 0,97² deu +0,00022 ± 0,00061. Em 128 obtive −0,05813 ± 0,00084 e +0,00089 ± 0,00088. A amplitude do campo latente nesse controle foi 0,99732 ± 0,00157 e 0,99907 ± 0,00147. Há variação do próprio lote. O exercício não permite atribuir todo o erro absoluto à realização cosmológica ou ao prior aproximado. [Controle 64](../saidas/c4/controle64.csv) · [Controle 128](../saidas/c4/controle128.csv).

## 3. Quanto custa relaxar a hipótese física

Repeti a aditiva de 50 céus em 64 liberando G−1 em log F. Também alterei a massa em p = 0 para separar o efeito do prior. A coluna de erro em p é a média dos desvios posteriores por céu, em pontos percentuais.

| F e massa em zero | p médio na escala fiducial | Erro p | Corr(A,p) | Viés / σ_ref | Cobertura | Largura / ref. |
|---|---:|---:|---:|---:|---:|---:|
| Restrita, 50% | 2,95% | 0,43 | 0,54 | −0,323 | 58% | 1,218 |
| Com estrelas, 50% | 2,74% | 0,91 | 0,78 | −0,583 | 58% | 1,784 |
| Com estrelas, 0,01% | 3,08% | 0,82 | 0,77 | −0,131 | 66% | 1,674 |

Ao liberar estrelas, o prior passa a influenciar a escolha entre amostra pura e contaminada. A alternativa quase contínua aproxima a média de 1, mas não satisfaz a largura. As cadeias curtas misturam pior nessa comparação. Os números das duas últimas linhas são exploratórios.

**Teste de falso positivo no próprio HMC.** Apliquei os dois modelos ao gêmeo multiplicativo dos céus 0–7 em 64. A verdade tem p = 0. Mantive a massa de 50% em zero e usei duas cadeias com transporte conjunto, 512 estados retidos em cada. Os erros padrão abaixo são entre céus. A última coluna compara cada ajuste com o limpo sem mitigação no mesmo céu.

| Resposta de F | p inferido | Probabilidade posterior média de p = 0 | ΔA pareado ± EP |
|---|---:|---:|---:|
| Sem estrelas | 2,010% ± 0,138 p.p. | 1,9% | +0,04340 ± 0,00290 |
| Com estrelas | 0,077% ± 0,027 p.p. | 91,6% | +0,00067 ± 0,00080 |

Nos 16 ajustes, o maior R̂ para a ou p foi 1,024. O erro do modelo restrito aparece mesmo com boa concordância entre as cadeias. Ao proibir que F responda ao mapa estelar, o ajuste atribui parte da tendência média aos intrusos e aumenta a amplitude para compensar a diluição que supõe existir. A liberdade extra protegeu contra esse erro no controle, ao custo da largura vista na aditiva. Este teste de oito pares é exploratório e fica fora do placar principal. [Resultados por céu](../saidas/c4/falsificacao.csv).

**O que mudaria o resultado.** Eu priorizaria uma amostra rotulada independente distribuída em densidade estelar, poeira, profundidade e região. Com erro externo de 0,003 em p, uma atualização gaussiana da covariância posterior projeta razão de desvios padrão de 1,08 no restrito de 64, 1,09 no modelo livre com o mesmo prior e 1,13 no restrito de 128. Isso equivale a cerca de 3.234 rótulos aleatórios ideais para a fração global de 3%. Erros de classificação e estratificação exigiriam mais. Um erro sistemático de 0,0015 na pureza já desloca A em aproximadamente 0,003 se ela for fixada. É uma [projeção](../saidas/c4/calibracao.csv), sem garantia de cobertura. Mais bins de z ajudam se compartilharem a lei de intrusão e tiverem campos suficientemente independentes. Um cruzamento com traçador limpo ajuda se a amplitude, o viés relativo e a sobreposição em redshift forem calibrados. Do contrário, o cruzado também mede um produto com a pureza.

## 4. Precisão numérica e convergência

Conferi 428 ajustes com mapas em CPU, incluindo 82 referências, 246 ajustes principais e 100 testes de sensibilidade. Os testes adicionais com outras sementes do amostrador ficam separados. Cada ajuste original teve uma cadeia com 48 iterações de aquecimento e 256 retidas em 64 ou 160 em 128. As propostas HMC do campo tiveram aceitação média de 91–92%. Na aditiva restrita, a mediana do tamanho efetivo por cadeia para a amplitude logarítmica foi 36,7 em 64 e 10,9 em 128. O erro de Monte Carlo da média de Â, estimado com oito blocos por cadeia, foi 0,00035 e 0,00062. Esses erros podem subestimar a incerteza quando há pouca mistura.

Repeti os primeiros oito céus aditivos em 64 e quatro em 128 com outra semente do amostrador. A tabela traz o máximo entre céus de R̂ dividido, calculado por postos normalizados e pela versão dobrada em torno da mediana. Usei prefixos de mesmo comprimento em cada par. Na variante livre, a massa em zero é de 50% salvo indicação.

| NSIDE | Modelo | Passos retidos por cadeia comparados | R̂ máx. a | R̂ máx. p |
|---:|---|---:|---:|---:|
| 64 | Restrito | 256 | 1,058 | 1,052 |
| 64 | Livre | 256 | 1,409 | 1,572 |
| 64 | Livre, massa de 0,01% | 256 | 1,185 | 1,204 |
| 128 | Restrito | 160 | 1,155 | 1,186 |
| 64 | Livre, transporte conjunto | 512 | 1,115 | 1,137 |
| 128 | Restrito, transporte conjunto | 384 | 1,049 | 1,062 |

Nos dois últimos testes, rodei duas cadeias novas por céu. Intercalei propostas de escala e de salto entre p = 0 e p > 0. Com z = g + Xβ, mantive (z + pG)/√a fixo ao passar para a′ = a exp(2h), usando h = p′−p no salto conjunto. A razão de Metropolis inclui o jacobiano exp((N+2)h) para N pixels. A concordância melhorou com o conjunto de mudanças, que inclui mais iterações. Ainda há diferenças relevantes, especialmente no modelo livre. No céu 5, as duas cadeias novas diferem em 0,0166 em A e 0,0070 em p. **Não estabeleci convergência por céu** e mantive os lotes originais na avaliação dos critérios. [Mistura](../saidas/c4/mistura.csv) · [Réplicas](../saidas/c4/replicas.csv).

Testei o gradiente por diferenças finitas (erro relativo máximo abaixo de 6,2 × 10⁻⁷), a reversibilidade do integrador, a equivalência dos operadores JAX e C++, a massa da proposta em zero e a razão de transporte contra a densidade completa. Conferi IDs, finitude, faixa física e normalização dos mapas. Nos quatro primeiros céus aditivos de cada resolução, reduzir o passo de quadratura de 0,00025 para um quarto mudou média e limites do intervalo em menos de 0,000003. [Testes em 64](../saidas/c4/testes64.txt) · [128](../saidas/c4/testes128.txt) · [Validação](../saidas/c4/verificacao.log).

## 5. Modelo e reprodução

Para cada pai i, e é o produto da área observada pela densidade fiducial, G é o mapa Gaia dividido por sua média em área e v é a variância de log na amplitude fiducial. Modelei

    n_i ∼ Poisson(e_i [M_i exp(g_i − a v_i/2) + p G_i])
    M_i = exp(X_i β),   F_i = M_i / ⟨M⟩,   pureza_i = M_i / (M_i + p G_i)
    D g ∼ N(0, a I)

O parâmetro a multiplica o espectro do log do campo. Reporto A = expm1(a v̄)/expm1(v̄), razão das variâncias do contraste para v̄ igual à média de v por área. Ambas valem 1 na injeção. Fora dela essa transformação não equivale exatamente a multiplicar todos os Cℓ do contraste por uma constante. A coluna `a_log` contém a média de a. A exposição usa a razão entre a contagem LRG total do bin e a soma de fpix, multiplicada pela soma de fpix dos filhos observados de cada pai.

Calculei ξ_g a partir de `cl_gauss` e, para cada par de pais necessário, agreguei expm1(ξ_g) de todos os pares de filhos com pesos proporcionais a fpix. Apliquei log1p à covariância agregada. Construí D por condicionais gaussianas de Vecchia, escolhendo até dez antecessores em ordem NESTED dentre os quarenta vizinhos mais próximos.

O intercepto absorve a densidade de galáxias. p está em unidades da densidade fiducial total. A fração global correspondente é p/(⟨M⟩+p). O campo não recebe mapas de imageamento como entrada no prior. D usa a covariância isotrópica do gerador e condicionais locais. A aproximação por dez vizinhos rompe a isotropia exata a grandes distâncias. A soma de lognormais nos filhos é aproximada por uma lognormal de dois momentos. Agrego as bases da seleção antes de exponenciar e ignoro a modulação da covariância pela variação subpixel de F. Não ajustei inclinação.

Usei 11 B-splines cúbicas em profundidade z, dois termos lineares em seeing z e E(B−V) e o produto seeing × profundidade. Padronizei os três mapas por área e limitei a ±4 desvios. Os desvios dos priors gaussianos dos coeficientes são √a vezes 0,12 por spline, 0,08 por termo linear e 0,05 para a interação. A variante livre inclui G−1 com escala 0,08. O prior de p é metade em zero e metade uniforme entre 0 e 0,15, salvo no teste de sensibilidade. O intercepto é uniforme entre −1 e 1, e a é log-uniforme entre 0,25 e 4. Nos cálculos iniciais usei densidades proporcionais a 1 e 1/a sem bordas. Impus depois limites largos para evitar uma posterior imprópria quando a taxa de galáxias tende a zero. A integração analítica do intercepto despreza as caudas e o código verifica que as bordas ficam a mais de dez desvios. Nenhuma amostra retida ativou os cortes.

Integrei β analiticamente. Para Q = DᵀD e Λ a precisão dos coeficientes na escala a = 1, a precisão marginal de z é [Q − QX(XᵀQX + Λ)⁻¹XᵀQ]/a. Amostrei y = z − (a−1)v/2 em JAX float64 com massa diagonal e integrador simétrico de dois estágios. Uma proposta local para p desloca y por −Δp G. Para a usei uma inversa-gama com correção de Metropolis. Integrei a condicional de a dado y por quadratura a cada estado retido e tomei média e percentis 16 e 84 da mistura. Calculei médias dos mapas a cada quatro estados, integrando a incerteza condicional de β. Para ler o resultado, use `from src.campo import carregar_campo` e `carregar_campo(64, "aditiva", 0)`. A pureza por pixel é a razão das intensidades médias sem clustering.

Na raiz com a venv instalada, o bloco abaixo usa um núcleo por processo. O acelerador C++ é opcional e só aplica DᵀD. Sem ele, o JAX usa índices esparsos diretamente. O lote foi executado em fatias de quatro céus e retomado por arquivo após interrupções de processos.

```bash
mkdir -p saidas/c4/cache
export TMPDIR="$PWD/saidas/c4/cache" XDG_CACHE_HOME="$PWD/saidas/c4/cache"
g++ -std=c++17 -O3 -march=native -fPIC -shared \
  -I .venv/lib/python3.12/site-packages/jaxlib/include \
  src/campo/esparsa.cc -o saidas/c4/cache/esparsa.so
rodar_campo() { espera-memoria 1500 && taskset -c 0 .venv/bin/python -B "$@"; }
for ns in 64 128; do
  if [ "$ns" = 64 ]; then fim=50; n=256; h=.71; else fim=32; n=160; h=.58; fi
  rodar_campo scripts/c4_rodar.py --ns "$ns" --montar
  rodar_campo scripts/c4_testes.py "$ns"
  rodar_campo scripts/c4_controles.py --ns "$ns" --fim "$fim"
  rodar_campo scripts/c4_rodar.py --ns "$ns" --modelo referencia --familias limpo \
    --fim "$fim" --amostras "$n" --passo "$h"
  rodar_campo scripts/c4_rodar.py --ns "$ns" --fim "$fim" --amostras "$n" --passo "$h"
done
rodar_campo scripts/c4_rodar.py --nome sobreposicao --modelo livre --familias aditiva
rodar_campo scripts/c4_rodar.py --nome variancia --modelo livre --familias aditiva --prob .0001
rodar_campo scripts/c4_rodar.py --nome replica --familias aditiva --fim 8 --amostras 512 --semente 901
rodar_campo scripts/c4_rodar.py --nome replica --modelo livre --familias aditiva --fim 8 \
  --amostras 512 --semente 901 --prob .0001
rodar_campo scripts/c4_rodar.py --nome replica_mista --modelo livre --familias aditiva --fim 8 --semente 901
rodar_campo scripts/c4_rodar.py --nome replica --ns 128 --familias aditiva --fim 4 \
  --passo .58 --amostras 160 --semente 901
for seed in 1421 3451; do
  for mod in restrito livre; do
    rodar_campo scripts/c4_falsificacao.py --modelo "$mod" --semente "$seed"
  done
  rodar_campo scripts/c4_rodar.py --nome transporte"$seed" --modelo livre --familias aditiva \
    --fim 8 --amostras 512 --semente "$seed" --intercalar
  rodar_campo scripts/c4_rodar.py --nome transporte"$seed" --ns 128 --familias aditiva \
    --fim 4 --amostras 384 --passo .58 --semente "$seed" --intercalar
done
for etapa in gemeos resultados diagnosticos replicas falsificacao figuras validar; do
  rodar_campo "scripts/c4_${etapa}.py"
done
```
