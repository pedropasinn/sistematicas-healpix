# Rodada 4 · inferência no nível do campo

## Protocolo antes dos ajustes

A rodada 2 mediu deslocamento pareado de −0,05880 ± 0,00046 na projeção linear. O valor previsto para diluição de 3% é −0,0591. A observação de uma tendência na média, por si só, só identifica a soma das duas populações.

Usarei os 50 céus locais 0–49 em NSIDE 64, com os mesmos pais parciais e contagens somadas. Cada ajuste vê apenas a contagem da própria versão, a geometria, os mapas e o espectro fiducial. Reservo δ, F e os pares para validação. A referência é o ajuste de campo sem correção nos limpos, com densidade livre. σ_ref é a dispersão amostral de Â nessa referência. Reportarei viés absoluto em módulo abaixo de 0,2 σ_ref, cobertura de A = 1 entre 55% e 80% em intervalos centrais de 68% e razão das meias larguras médias abaixo de 1,20, por família. Também medirei deslocamentos pareados e incerteza entre céus.

Vou separar dois experimentos. No restrito, só intrusos têm resposta direta à densidade estelar. No de sobreposição, também permito que a completude das galáxias dependa dela. Essa distinção mede o quanto da identificação vem da restrição física e quanto vem da variância do campo. A fração global será desconhecida, com hipótese pontual de amostra pura e alternativa contínua. A pureza local varia com os mapas.

## Construção do campo

Agreguei os 50 trios em 23.838 pais NSIDE 64 com conservação exata das contagens. Para cada par de pais próximo somei a correlação lognormal de todos os pares de filhos com as áreas reais. A variância média do log da intensidade agregada por igualdade de momentos é 0,05633. A aproximação local de Vecchia usa até dez vizinhos anteriores na ordem NESTED. Estimo a resposta com uma spline cúbica em profundidade z, seeing, E(B−V) e interação seeing × profundidade, avaliados nos filhos antes de agregar.

## Amostragem e piloto

Amostro o log da intensidade das galáxias com HMC em JAX. Integro analiticamente os coeficientes da seleção com prior gaussiano e intercepto plano, incluindo a incerteza ao reconstruir os mapas. Alterno atualizações de Metropolis para a amplitude e a fração estelar. A proposta de fração desloca o campo no sentido oposto ao molde estelar e mistura um átomo em zero com uma parte contínua. A aceitação usa a razão exata de Poisson, com correção da proposta reversa. O piloto técnico de 40 iterações nos dois primeiros trios deu p médio 0,0302 na aditiva, sem usar p verdadeiro no ajuste. Esse piloto não avalia cobertura.

## Verificação numérica

No ensaio em NSIDE 64, o gradiente concordou com diferenças finitas a 6,2 × 10⁻⁷ relativos. Conferi reversibilidade, o produto esparso acelerado contra a implementação JAX direta, e as chances de transição para p = 0 contra quadratura. Os 50 ajustes de referência deram média preliminar de 0,99652 e cobertura de 52% nas amostras brutas. Isso já exige distinguir o erro absoluto da resposta à injeção. Vou integrar a distribuição condicional de A para reduzir o ruído numérico dos quantis e mostrar ambos. Para a segunda resolução preparei 93.802 pixels e fixei as primeiras 32 sementes por custo. No teste de sobreposição vou também reduzir a massa a priori da hipótese pura para 0,0001, para observar a degenerescência contínua.

## Controle independente da verossimilhança

Apliquei o mesmo filtro quadrático D aos campos verdadeiros e às contagens dos 50 céus em 64, subtraindo o termo fatorial de Poisson e normalizando pelo traço calculado diretamente dos pares de filhos. A amplitude latente média foi 0,99732 ± 0,00157 e a limpa 0,99849 ± 0,00279 (erros padrão). Subtrair só a tendência média conhecida na aditiva deslocou a amplitude em −0,05880 ± 0,00058. Dividir ainda pela pureza ao quadrado reduziu o deslocamento para +0,00022 ± 0,00061. A diluição explica a falha das regressões nesse lote. Este controle usa a verdade e não participa da inferência. Ver [diagnóstico](../saidas/c4/controle64.log).

## NSIDE 64 fechado · 50 céus por linha

σ_ref = 0,01563. A é a razão de variâncias do contraste para a variância logarítmica típica, A = expm1(a v̄)/expm1(v̄). O multiplicador direto a do espectro logarítmico também está no CSV. A média e os quantis principais integram a condicional de a em cada estado pós-aquecimento.

| Ajuste | Â médio | Viés / σ_ref | Cobertura | Largura / ref. |
|---|---:|---:|---:|---:|
| Limpo sem mitigação | 0,99657 | −0,220 | 50% | 1,000 |
| Limpo | 0,99653 | −0,222 | 54% | 1,009 |
| Não linear | 0,99673 | −0,209 | 56% | 1,006 |
| Aditiva | 0,99496 | −0,323 | 58% | 1,218 |
| Aditiva com resposta estelar em F e prior contínuo dominante | 0,99795 | −0,131 | 66% | 1,674 |

O deslocamento aditivo pareado contra o limpo sem mitigação caiu para −0,00161 ± 0,00130, mas o resultado absoluto não passa. O modelo restrito recuperou 2,95% em amplitude estelar com desvio posterior típico 0,43 ponto percentual. Abrindo a resposta estelar em F e favorecendo a parte contínua, 3,08% ± 0,82 ponto e correlação posterior média com A de 0,77. A hipótese de pureza exata não apareceu nas trajetórias aditivas restritas. A identificação pela variância existe e custa informação.

## Falsificação por gêmeos

Em cada céu criei um controle multiplicativo com a mesma tendência média 0,97 + 0,03 G da aditiva. Um ajuste só da média deu diferença de 0,011 ± 0,012 ponto percentual entre os coeficientes estelares em 64. Usando o segundo momento fatorial com tendência estelar também livre, a diferença estimada de p foi 2,942 ± 0,041 pontos em 64 e 2,981 ± 0,034 em 128. Estes erros são pareados sobre os céus, não a precisão em uma observação. A dispersão de p em um céu aditivo foi 1,18 ponto em 64 e 0,84 em 128. Ver [controle](../saidas/c4/gemeos.log).

## Verificações adicionais

Também em NSIDE 128 o teste do gradiente passou (erro 5,41 × 10⁻⁷). O controle sem ajuste do campo latente deu 0,99907 ± 0,00147. A versão aditiva, corrigida só na média, ficou 0,05813 ± 0,00084 abaixo da limpa. Com a pureza conhecida o deslocamento foi +0,00089 ± 0,00088. Mantive esse cálculo separado do HMC. Os produtos de cada céu podem ser lidos com `src.campo.carregar_campo(ns, familia, semente)`, que retorna hpix, δ, F, as duas intensidades médias e a pureza local.

Na aproximação gaussiana da covariância posterior, uma medida independente de p com erro 0,003 reduziria a razão de desvios padrão de 1,21 para 1,08 no restrito e de 1,63 para 1,10 no modelo com resposta estelar livre e prior contínuo dominante em 64. É uma projeção de informação, não um resultado no teste de largura.

## Modelo e reprodução

Para cada pai i, e é o produto da área observada pela densidade fiducial, G é o mapa Gaia dividido por sua média em área e v é a variância de log na amplitude fiducial. Modelei

    n_i ∼ Poisson(e_i [M_i exp(g_i − a v_i/2) + p G_i])
    M_i = exp(X_i β),   F_i = M_i / ⟨M⟩,   pureza_i = M_i / (M_i + p G_i)
    D g ∼ N(0, a I)

O intercepto absorve a densidade de galáxias. p está em unidades da densidade fiducial total. A fração global correspondente é p/(⟨M⟩+p). O campo não recebe mapas de imageamento como entrada no prior. D usa a covariância isotrópica do gerador e condicionais locais. A aproximação por dez vizinhos rompe a isotropia exata a grandes distâncias. A soma de lognormais nos filhos é aproximada por uma lognormal de dois momentos. Agrego as bases da seleção antes de exponenciar e ignoro a modulação da covariância pela variação subpixel de F. Não ajustei inclinação.

Usei 11 B-splines em profundidade z, seeing z, E(B−V) e produto seeing × profundidade. Padronizei os três mapas por área e limitei a ±4 desvios. Os desvios dos priors gaussianos dos coeficientes são √a vezes 0,12 por spline, 0,08 por termo linear e 0,05 para a interação. A variante livre inclui G−1 com escala 0,08. O prior de p é metade em zero e metade uniforme em [0, 0,15], salvo no teste de sensibilidade. Intercepto plano em [−1,1], a log-uniforme em [0,25, 4]. Nos cálculos iniciais integrei como planos sem bordas. Impus depois limites largos para evitar uma posterior imprópria quando a taxa de galáxias tende a zero. A integração analítica do intercepto despreza as caudas e o código verifica que as bordas ficam a mais de dez desvios. Nenhuma amostra retida ativou os cortes.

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
for etapa in gemeos resultados diagnosticos replicas figuras validar; do
  rodar_campo "scripts/c4_${etapa}.py"
done
```
