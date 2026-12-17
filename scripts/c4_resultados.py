"""Resume somente os lotes finalizados. Rode na raiz do projeto."""
from c4_rodar import OUT
from src.campo.metricas import individuais, resumo
import argparse
import pandas as pd


def coletar(nomes, resolucoes):
    linhas = []
    for ns in resolucoes:
        for nome in nomes:
            for pasta in sorted((OUT/nome/f'ns{ns}').glob('*')):
                if pasta.is_dir():
                    linhas.extend(individuais(nome,ns,pasta.name))
    t = pd.DataFrame(linhas)
    assert not t.duplicated(['nome','ns','modelo','familia','i']).any()
    return t, pd.DataFrame(resumo(t))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--nomes', nargs='+', default=['principal','variancia','sobreposicao'])
    p.add_argument('--ns', nargs='+', type=int, default=[64,128])
    p.add_argument('--prefixo', default='')
    args = p.parse_args()
    t, r = coletar(args.nomes,args.ns)
    t.to_csv(OUT/(args.prefixo+'ceus.csv'), index=False)
    r.to_csv(OUT/(args.prefixo+'resumo.csv'), index=False)
    print(r.T.round(6).to_string())
