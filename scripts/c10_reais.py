"""Reajuste de controle com a mesma construção de dobras que no lote."""
from c10_ambiente import OUT
import numpy as np
from src import dados, dobras, metodos

if __name__ == "__main__":
    t = dados.carregar_tabela()
    for geo in ("blocos_8","aleatorias"):
        h = t["hpix"]
        d = dobras.blocos(h,8,5,42) if geo=="blocos_8" else dobras.aleatorias(h,5,42)
        for met in ("linear","quadratica","boost"):
            arq = OUT/f"F_{met}_{geo}.npy"
            if arq.exists():
                continue
            if met=="boost":
                p = np.zeros(len(h))
                for k in range(5):
                    parte = OUT/f"boost_{geo}_{k}.npy"
                    te,va = d==k, d==(k+1)%5
                    tr = ~(te|va)
                    if not parte.exists():
                        n,f,s = t["n"],t["fpix"],t["s"]
                        modelo = metodos.ajustar_boost(n[tr],f[tr],s[tr],s[va],n[va],f[va],
                                                       semente=0,num_threads=2)
                        np.save(parte,modelo(s[te]))
                    p[te] = np.load(parte)
                    print(geo,k,flush=True)
                p = metodos.normalizar(p,t["fpix"])
            else:
                p = metodos.prever_fora_da_dobra(met,t["n"],t["fpix"],t["s"],d)
            assert np.isfinite(p).all() and np.all(p>0)
            temp = arq.with_suffix(".part.npy")
            np.save(temp,p)
            temp.replace(arq)
            print(arq,flush=True)
