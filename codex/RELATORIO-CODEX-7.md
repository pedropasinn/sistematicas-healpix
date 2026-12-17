# Rodada 7 · dependência do contexto e transporte da calibração

## Plano antes de medir as variantes

Repito o [teste da rodada 5](RELATORIO-CODEX-5.md) em NSIDE 64 nos mesmos 50 campos lognormais 0–49 e 10 gaussianos do piloto. É desenvolvimento em padrões e sementes conhecidos. Uso sempre o mesmo estimador fatorial de A com densidade de desenho, σ_ref do limpo bruto, a mesma geometria de 23.838 pais e os mesmos pseudoespectros com subtração de ruído. A régua para liberar o script da A100 é a conjunção dos valores centrais anteriores.

1. RMS relativo de F menor que o da projeção linear 16 em pelo menos 3 das 5 famílias.
2. Perturbação em módulo do auto nos limpos frente ao bruto menor que a do bloco 8 em ℓ 2–9 e 80–129, nos dois lotes. Mostrar também remoção com sinal, pois o bloco acrescenta potência na banda alta.
3. Viés absoluto |média(Â)−1| abaixo de 0,2 σ_ref nas quatro famílias não aditivas. Mostrar separadamente Δ frente ao limpo pareado, incerteza e deslocamento próprio − outro.

Os testes extras fora do prior medem transporte sem alterar a régua. Não recalibro nos 50. Usarei primeiro duas e cinco partes de blocos NSIDE 8, depois mínimos quadrados generalizados com S + N e por fim um termo de invariância com o mesmo F em quatro realizações. Em todos os casos usarei o prior largo da rodada 5, com os momentos de treino salvos. A origem dos pesos será trocada em todas as combinações i,j de cada família fixa.

Para H + I, fixo de antemão o largo original como H comum, para distinguir calibração de mudanças no ajuste. Repetirei com a extensão P10 r e z. Em 1.536 campos novos, sementes 30.000–31.535, vou medir a transferência de potência em bandas e o deslocamento de A contra o limpo pareado, condicionando nos pesos da mistura e na amplitude estimada de F. Calibro a resposta multiplicativa. A aditiva fica como teste de quebra de pureza. A calibração não altera os mapas, só as estatísticas. Repetirei a interação poeira × seeing e a mesma ondulação ortogonal a Q da rodada 5. O teste extra de resposta direta a P10 verifica se as duas novas colunas são utilizadas.
