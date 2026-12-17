"""Falsificação: transportar a fração absoluta real para o gêmeo e para 3%."""
from c8_ambiente import OUT,ROOT
from src.campo.calibrado import cadeia
from src.campo.posterior import Modelo
from src.campo.metricas import integrar
from src.campo.dados import MOCKS
from src.campo.segundo_momento import gemeo
import numpy as np
import pandas as pd

def avaliar():
    ref=pd.read_csv(OUT/'pureza.csv').set_index('bin').loc[1]
    base=pd.read_csv(ROOT/'saidas/c4/ceus.csv').query("ns==64 and modelo=='referencia'").set_index('i')
    with np.load(ROOT/'saidas/c4/ns64/dados.npz') as f:
        inv=f['inv']
    with np.load(MOCKS/'geometria.npz') as f:
        fp=f['fpix']
    linhas=[]
    for mod,fam in [('restrito','gemeo'),('livre','aditiva')]:
        m=Modelo(64,mod)
        for i in (0,4):
            ids=list(range(i,i+4))
            path=OUT/'reais'/falsificacao_nome(mod,i)
            if path.exists():
                with np.load(path) as f:
                    np.testing.assert_allclose([f['mu'],f['sd']],[ref.p,ref.sd])
                    tr=f['tr']
            else:
                if fam=='gemeo':
                    n=np.column_stack([gemeo(m,inv,fp,j) for j in ids])
                else:
                    n=m.n[:,ids,2]
                tr=cadeia(m,n.astype(float),np.full(4,ref.p),np.full(4,ref.sd),[814,64,i],224)
                path.parent.mkdir(exist_ok=True,parents=True)
                np.savez(path,tr=tr,mu=ref.p,sd=ref.sd)
            for j,k in enumerate(ids):
                a,p,q=tr[:,:3,j].T
                r=integrar(m,q,p)
                linhas.append(dict(familia=fam,i=k,modelo=mod,p=p.mean(),sd_p=p.std(),
                    desloc=r['A']-base.at[k,'A'],**r))
    d=pd.DataFrame(linhas)
    d.to_csv(OUT/'literal.csv',index=False)
    print(d.groupby('familia')[['desloc','p','A']].agg(['mean','sem']).to_string())


def falsificacao_nome(mod,i):
    return f'literal/{mod}-{i}.npz'


if __name__=='__main__':
    avaliar()
