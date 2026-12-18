"""Entradas mínimas e ZIP autocontido. Sem real, sem campos verdadeiros."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import shutil
import argparse
import numpy as np
from c11_sht import aneis

root=Path(__file__).resolve().parents[1]
out=root/'saidas/c11'
base=root/'saidas/c8/entrada'


def entrada(ns):
    import healpy as hp
    if ns==256:
        f=np.load(base/'ns256.npz')
        dados={k:f[k] for k in ['x','e','n','v','g','hpix']}
        cl=np.load(root/'saidas/mocks/bin1/geometria.npz')['cl_gauss']
        path=out/'entrada'
    else:
        path=out/'mini'
        rng=np.random.default_rng(33)
        h=rng.permutation(hp.nside2npix(ns))[:6*ns*ns]
        e=np.full(len(h),4.)
        x=rng.normal(size=(len(h),14))
        g=np.exp(.5*rng.normal(size=len(h))-.125)
        cl=.1*4*np.pi*np.ones(3*ns)/(3*ns)**2
        dados=dict(x=x,g=g,v=np.full(len(h),.1),n=rng.poisson(4.,size=(len(h),1,3)),e=e,hpix=h)
    path.mkdir(exist_ok=True)
    np.savez_compressed(path/'nativo.npz',cl=cl,**dados,**aneis(ns,dados['hpix']))
    shutil.copyfile(base/'prior.csv',path/'prior.csv')


def pacote():
    with ZipFile(out/'c11_256.zip','w',ZIP_DEFLATED) as z:
        for nome in ('gpu','diagnostico','orbita','sht','harmonico'):
            s='scripts/c11_'+nome+'.py'
            z.write(root/s,s)
        for f in ('nativo.npz','prior.csv'):
            z.write(out/'entrada'/f,'saidas/c11/entrada/'+f)
        z.writestr('LEIA-ME.md','''# Colab A100 · NSIDE 256
Extraia na raiz de trabalho. Dependências numpy, scipy e jax com CUDA.
O comando padrão faz quatro céus nas três famílias com prior misto, quatro cadeias, 400 + 2000.
Começa no céu limpo 0. Para limitar o custo use --fim 1 --familias limpo e retome depois sem esses argumentos.
As saídas ficam em saidas/c11/a100. Retomar com a mesma configuração reutiliza céus completos e checkpoints.
Guarde a pasta das saídas entre sessões. O segundo comando recompõe o CSV de todos os céus completos.

    python -Bu scripts/c11_gpu.py
    python -B scripts/c11_diagnostico.py saidas/c11/a100 saidas/c11/a100/resumo.csv

Use --prior calibrado para o outro prior. Para medir o tempo sem misturar produções use
--saida saidas/c11/piloto --fim 1 --familias limpo --aquecimento 50 --retidos 100.
''')
    print(out/'c11_256.zip',(out/'c11_256.zip').stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mini',action='store_true')
    p.add_argument('--zip',action='store_true')
    args=p.parse_args()
    if args.zip:
        pacote()
    else:
        entrada(16 if args.mini else 256)
