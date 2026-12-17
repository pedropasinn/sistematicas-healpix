"""Gera os dados do lote para a aba "Lote de céus" do painel e os injeta no HTML."""
import json, math, re
import pandas as pd
t = pd.read_csv('saidas/lote/tabela.csv')
f = lambda v, n=4: None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), n)
d = {f"{r.familia}|{r.metodo}|{r.geom}": [int(r.ceus), f(r['R 2–10']), f(r['EP 2–10']), f(r['R 80–130']), f(r['EP 80–130']), f(r.erro_F * 100, 2)]
     for _, r in t.iterrows()}
p = 'notas/painel/index.html'
s = open(p).read()
s = re.sub(r'(<script id="lotejs" type="application/json">).*?(</script>)', lambda m: m.group(1) + json.dumps(d, allow_nan=False) + m.group(2), s, flags=re.S)
open(p, 'w').write(s)
print(len(d), 'linhas no painel')
