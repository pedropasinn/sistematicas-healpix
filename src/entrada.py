"""Carregador genérico de mapas HEALPix para dados de outro survey.

`carregar_mapas` lê o mapa de contagens, a fração de área (ou máscara) e os moldes de
sistemáticas e devolve exatamente o mesmo dicionário que `src.dados.carregar_tabela`, de modo
que os métodos de `src.metodos`, os espectros de `src.espectro` e os scripts funcionem sem
mudança. Chaves devolvidas:

  hpix   índices RING dos pixels válidos (inteiros, em ordem crescente)
  n      contagens inteiras (int64)
  fpix   fração de área observada em [0, 1]
  s      matriz N×K dos moldes, nas unidades em que vieram (sem padronizar)
  nomes  nomes dos K moldes
  regiao rótulo por pixel (array de objetos)
  nside, area_pix_deg2
  peso_linear_publico  peso/densidade de referência, se houver; NaN caso contrário
  ra, dec  centro de cada pixel, em graus (carregar_tabela também os devolve)

Cada quantidade vem de uma "fonte", que pode ser:

  * caminho de arquivo FITS (str ou Path, aceita .fits.gz):
      - mapa completo no formato HEALPix (lido com healpy.read_map), ou
      - tabela parcial com uma coluna de índice de pixel (HPXPIXEL, PIXEL, HPIX...);
  * caminho de arquivo .npy com um mapa completo;
  * array numpy 1D com um mapa completo (tamanho 12·nside²);
  * tupla (hpix, valores) com um mapa parcial;
  * dicionário com a fonte e opções próprias, por exemplo
      {"arquivo": "mapas.fits", "coluna": "EBV", "hdu": 1, "coluna_pixel": "HPXPIXEL",
       "ordenacao": "NESTED", "nside": 1024}
    (no lugar de "arquivo" pode vir "array" ou "hpix" + "valores").

Nada aqui depende do survey: nside, ordenação, colunas, corte em f_pix e rótulos de região são
parâmetros. Pixels com NaN, ±inf ou hp.UNSEEN são tratados como não observados.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Callable, Mapping

import healpy as hp
import numpy as np

COLUNAS_PIXEL = ("HPXPIXEL", "HPIX", "PIXEL", "IPIX", "PIX", "HEALPIX")


class AvisoEntrada(UserWarning):
    """Aviso de leitura: algo foi convertido, reamostrado ou descartado."""


def _avisar(msg: str) -> None:
    warnings.warn(msg, AvisoEntrada, stacklevel=3)


# ------------------------------------------------------------------ leitura de uma fonte

class _Parcial:
    """Mapa em representação parcial: pixels RING ordenados e valores finitos."""

    def __init__(self, nside: int, hpix: np.ndarray, valores: np.ndarray, rotulo: str,
                 tabela_parcial: bool):
        self.nside = int(nside)
        self.hpix = hpix
        self.valores = valores
        self.rotulo = rotulo
        self.tabela_parcial = tabela_parcial   # pixels ausentes significam "não listados"

    def buscar(self, alvo: np.ndarray, padrao=np.nan):
        """Valores nos pixels `alvo`; `padrao` onde o pixel não está presente."""
        i = np.searchsorted(self.hpix, alvo)
        i = np.clip(i, 0, max(len(self.hpix) - 1, 0))
        achou = (self.hpix[i] == alvo) if len(self.hpix) else np.zeros(len(alvo), bool)
        out = np.full(len(alvo), padrao, dtype=float)
        out[achou] = self.valores[i[achou]]
        return out, achou


def _invalidos(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return ~np.isfinite(v) | (v <= hp.UNSEEN * 0.999)


def _ordenacao(valor, rotulo: str) -> str:
    if valor is None:
        return "RING"
    v = str(valor).strip().upper()
    if v in ("RING", "R"):
        return "RING"
    if v in ("NESTED", "NEST", "N"):
        return "NESTED"
    raise ValueError(f"{rotulo}: ordenação '{valor}' desconhecida; use 'RING' ou 'NESTED'.")


def _nside_valido(nside, rotulo: str) -> int:
    if nside is None or not hp.isnsideok(int(nside), nest=True):
        raise ValueError(f"{rotulo}: nside={nside} inválido (deve ser potência de 2).")
    return int(nside)


def _de_completo(m: np.ndarray, ordem: str, rotulo: str) -> _Parcial:
    m = np.asarray(m, float).ravel()
    try:
        nside = hp.npix2nside(len(m))
    except ValueError:
        raise ValueError(
            f"{rotulo}: array com {len(m)} elementos não é um mapa HEALPix completo "
            "(precisa ter 12·nside² elementos). Para mapa parcial passe (hpix, valores) e nside."
        ) from None
    hpix = np.arange(len(m), dtype=np.int64)
    ok = ~_invalidos(m)
    hpix, v = hpix[ok], m[ok]
    if ordem == "NESTED":
        _avisar(f"{rotulo}: mapa em ordenação NESTED convertido para RING.")
        hpix = hp.nest2ring(nside, hpix).astype(np.int64)
        j = np.argsort(hpix)
        hpix, v = hpix[j], v[j]
    return _Parcial(nside, hpix, v, rotulo, tabela_parcial=False)


def _de_parcial(hpix, valores, nside, ordem: str, rotulo: str) -> _Parcial:
    nside = _nside_valido(nside, rotulo + " (mapa parcial: informe nside)")
    h = np.asarray(hpix)
    v = np.asarray(valores, float).ravel()
    if h.ndim != 1 or len(h) != len(v):
        raise ValueError(f"{rotulo}: hpix e valores precisam ser vetores do mesmo tamanho "
                         f"({h.shape} e {v.shape}).")
    if len(h) and h.dtype.kind == "f":
        if np.any(h != np.round(h)):
            raise ValueError(f"{rotulo}: a coluna de pixel tem valores não inteiros.")
    h = h.astype(np.int64)
    npix = hp.nside2npix(nside)
    if len(h) and (h.min() < 0 or h.max() >= npix):
        raise ValueError(f"{rotulo}: índices de pixel fora de [0, {npix - 1}] para nside={nside}; "
                         "confira o nside e a ordenação.")
    if len(np.unique(h)) != len(h):
        raise ValueError(f"{rotulo}: há pixels repetidos na tabela.")
    if ordem == "NESTED":
        _avisar(f"{rotulo}: índices em ordenação NESTED convertidos para RING.")
        h = hp.nest2ring(nside, h).astype(np.int64)
    ok = ~_invalidos(v)
    h, v = h[ok], v[ok]
    j = np.argsort(h)
    return _Parcial(nside, h[j], v[j], rotulo, tabela_parcial=True)


def _cabecalho(arquivo: Path, hdu):
    from astropy.io import fits
    with fits.open(arquivo, memmap=False) as f:
        try:
            u = f[hdu]
        except (IndexError, KeyError):
            raise ValueError(f"{arquivo}: HDU {hdu!r} não existe (o arquivo tem {len(f)}).") from None
        cab = u.header.copy()
        colunas = list(u.columns.names) if getattr(u, "columns", None) is not None else []
        return cab, colunas


def _achar_coluna(colunas: list[str], pedida, rotulo: str, arquivo) -> str:
    mapa = {c.upper(): c for c in colunas}
    if isinstance(pedida, (int, np.integer)):
        if not 0 <= pedida < len(colunas):
            raise ValueError(f"{rotulo}: coluna {pedida} não existe em {arquivo} ({colunas}).")
        return colunas[pedida]
    if str(pedida).upper() not in mapa:
        raise ValueError(f"{rotulo}: coluna '{pedida}' não existe em {arquivo}. "
                         f"Colunas disponíveis: {colunas}")
    return mapa[str(pedida).upper()]


def _ler_fits(arquivo: Path, coluna, hdu, coluna_pixel, ordenacao, nside, rotulo) -> _Parcial:
    if not arquivo.exists():
        raise FileNotFoundError(f"{rotulo}: arquivo {arquivo} não encontrado.")
    cab, colunas = _cabecalho(arquivo, hdu)
    ordem_cab = cab.get("ORDERING")
    nside_cab = cab.get("NSIDE")
    if ordenacao is not None:
        ordem = _ordenacao(ordenacao, rotulo)
        if ordem_cab and _ordenacao(ordem_cab, rotulo) != ordem:
            _avisar(f"{rotulo}: o cabeçalho diz ORDERING={ordem_cab}, mas foi pedido {ordem}; "
                    "uso o pedido.")
    elif ordem_cab:
        ordem = _ordenacao(ordem_cab, rotulo)
    else:
        ordem = "RING"
        _avisar(f"{rotulo}: {arquivo.name} não declara ORDERING; assumo RING "
                "(passe ordenacao='NESTED' se não for).")

    # tabela parcial: tem coluna de pixel
    upper = [c.upper() for c in colunas]
    if coluna_pixel is not None:
        col_pix = _achar_coluna(colunas, coluna_pixel, rotulo, arquivo)
    else:
        col_pix = next((colunas[upper.index(c)] for c in COLUNAS_PIXEL if c in upper), None)
    parcial = col_pix is not None or str(cab.get("INDXSCHM", "")).strip().upper() == "EXPLICIT"

    if parcial:
        if col_pix is None:
            raise ValueError(f"{rotulo}: {arquivo.name} é parcial (INDXSCHM=EXPLICIT) mas não achei "
                             f"a coluna de pixel; informe coluna_pixel. Colunas: {colunas}")
        outras = [c for c in colunas if c != col_pix]
        if coluna is None:
            if len(outras) != 1:
                raise ValueError(f"{rotulo}: {arquivo.name} tem várias colunas; informe qual usar "
                                 f"(coluna=...). Colunas: {outras}")
            coluna = outras[0]
        nome_col = _achar_coluna(colunas, coluna, rotulo, arquivo)
        if nside is None and nside_cab is not None:
            nside = int(nside_cab)
        elif nside is not None and nside_cab is not None and int(nside_cab) != int(nside):
            raise ValueError(f"{rotulo}: nside={nside} pedido, mas o cabeçalho diz NSIDE={nside_cab}.")
        if nside is None:
            raise ValueError(f"{rotulo}: {arquivo.name} é tabela parcial sem NSIDE no cabeçalho; "
                             "informe nside.")
        from astropy.io import fits
        with fits.open(arquivo, memmap=False) as f:
            dados = f[hdu].data
            h = np.asarray(dados[col_pix])
            v = np.asarray(dados[nome_col])
        if v.ndim != 1:
            raise ValueError(f"{rotulo}: a coluna '{nome_col}' é vetorial ({v.shape}); "
                             "não é um mapa parcial.")
        return _de_parcial(h, v, nside, ordem, f"{rotulo} [{arquivo.name}:{nome_col}]")

    # mapa completo: healpy.read_map, sem reordenar (convertemos nós mesmos)
    if coluna is not None:
        campo = colunas.index(_achar_coluna(colunas, coluna, rotulo, arquivo))
    else:
        campo = 0
        if len(colunas) > 1:
            _avisar(f"{rotulo}: {arquivo.name} tem {len(colunas)} colunas; uso a primeira "
                    f"('{colunas[0]}'). Passe coluna=... para escolher.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = hp.read_map(str(arquivo), field=campo, hdu=hdu, nest=None, dtype=None)
    if nside is not None and hp.npix2nside(len(m)) != int(nside):
        raise ValueError(f"{rotulo}: nside={nside} pedido, mas o mapa tem nside={hp.npix2nside(len(m))}.")
    nome = colunas[campo] if colunas else str(campo)
    return _de_completo(m, ordem, f"{rotulo} [{arquivo.name}:{nome}]")


def _ler_fonte(fonte, rotulo: str, padroes: dict) -> _Parcial:
    op = dict(padroes)
    if isinstance(fonte, Mapping):
        fonte = dict(fonte)
        op.update({k: fonte.pop(k) for k in list(fonte) if k in op})
        if "arquivo" in fonte:
            fonte_bruta = fonte.pop("arquivo")
        elif "array" in fonte:
            fonte_bruta = fonte.pop("array")
        elif "hpix" in fonte and "valores" in fonte:
            fonte_bruta = (fonte.pop("hpix"), fonte.pop("valores"))
        else:
            raise ValueError(f"{rotulo}: dicionário de fonte precisa de 'arquivo', 'array' ou "
                             "'hpix' + 'valores'.")
        if fonte:
            raise ValueError(f"{rotulo}: opções desconhecidas na fonte: {sorted(fonte)}. "
                             f"Aceitas: {sorted(op)}")
        fonte = fonte_bruta

    if isinstance(fonte, (str, Path)):
        p = Path(fonte)
        if p.suffix == ".npy":
            return _de_completo(np.load(p), _ordenacao(op["ordenacao"], rotulo), f"{rotulo} [{p.name}]")
        return _ler_fits(p, op["coluna"], op["hdu"], op["coluna_pixel"], op["ordenacao"],
                         op["nside"], rotulo)
    if isinstance(fonte, tuple) and len(fonte) == 2:
        return _de_parcial(fonte[0], fonte[1], op["nside"], _ordenacao(op["ordenacao"], rotulo), rotulo)
    if isinstance(fonte, np.ndarray) or isinstance(fonte, list):
        a = np.asarray(fonte)
        if a.ndim != 1:
            raise ValueError(f"{rotulo}: esperava um mapa 1D, recebi forma {a.shape}.")
        p = _de_completo(a, _ordenacao(op["ordenacao"], rotulo), rotulo)
        if op["nside"] is not None and p.nside != int(op["nside"]):
            raise ValueError(f"{rotulo}: nside={op['nside']} pedido, mas o array tem nside={p.nside}.")
        return p
    raise TypeError(f"{rotulo}: tipo de fonte não reconhecido ({type(fonte).__name__}).")


# ------------------------------------------------------------------ reamostragem

def _reamostrar(p: _Parcial, nside: int, tipo: str) -> _Parcial:
    """Leva `p` ao nside alvo com healpy.ud_grade.

    contagem: só degrada; soma os filhos (ausentes contam 0).
    fracao:   média dos filhos com ausentes = 0 ao degradar; cópia ao refinar.
    molde:    média dos filhos observados ao degradar; cópia ao refinar.
    rotulo:   só aceita códigos inteiros; cópia ao refinar, moda dos filhos ao degradar.
    """
    if p.nside == nside:
        return p
    sentido = "degradado" if nside < p.nside else "refinado"
    if tipo == "contagem" and nside > p.nside:
        raise ValueError(f"{p.rotulo}: não dá para refinar contagens de nside={p.nside} para "
                         f"{nside} (não há como repartir galáxias entre subpixels). Use o nside "
                         "das contagens como alvo.")
    _avisar(f"{p.rotulo}: {sentido} de nside={p.nside} para {nside} com healpy.ud_grade ({tipo}).")
    npix = hp.nside2npix(p.nside)
    cheio = np.full(npix, hp.UNSEEN)
    cheio[p.hpix] = p.valores
    visto = np.zeros(npix)
    visto[p.hpix] = 1.0
    algum = hp.ud_grade(visto, nside, power=0) > 0          # pai com ao menos um filho observado
    if tipo in ("contagem", "fracao"):
        zero = np.where(cheio == hp.UNSEEN, 0.0, cheio)
        m = hp.ud_grade(zero, nside, power=-2 if tipo == "contagem" else 0)
    elif tipo == "molde" or nside > p.nside:
        m = hp.ud_grade(cheio, nside, pess=False)
    else:                                                     # rótulo degradado: moda
        r = (p.nside // nside) ** 2
        nest = hp.reorder(cheio, r2n=True).reshape(-1, r)
        m = np.full(len(nest), hp.UNSEEN)
        for i, linha in enumerate(nest):
            ok = linha != hp.UNSEEN
            if ok.any():
                val, cnt = np.unique(linha[ok], return_counts=True)
                m[i] = val[cnt.argmax()]
        m = hp.reorder(m, n2r=True)
    h = np.flatnonzero(algum & ~_invalidos(m)).astype(np.int64)
    return _Parcial(nside, h, np.asarray(m, float)[h], p.rotulo, p.tabela_parcial)


# ------------------------------------------------------------------ função principal

def colunas_da_tabela(arquivo, colunas=None, excluir=(), **opcoes) -> dict:
    """Atalho: {nome: fonte} para várias colunas do mesmo arquivo FITS.

    Sem `colunas`, usa todas as colunas numéricas escalares exceto a de pixel e as de `excluir`.
    `opcoes` (hdu, coluna_pixel, ordenacao, nside) valem para todas.
    """
    if colunas is None:
        cab, todas = _cabecalho(Path(arquivo), opcoes.get("hdu", 1))
        from astropy.io import fits
        with fits.open(arquivo, memmap=False) as f:
            cols = f[opcoes.get("hdu", 1)].columns
            numericas = {c.name for c in cols if c.format[-1] in "BIJKED" and
                         (c.format[:-1] in ("", "1"))}
        fora = {c.upper() for c in (*COLUNAS_PIXEL, *excluir)}
        if opcoes.get("coluna_pixel"):
            fora.add(str(opcoes["coluna_pixel"]).upper())
        colunas = [c for c in todas if c in numericas and c.upper() not in fora]
    return {c: {"arquivo": arquivo, "coluna": c, **opcoes} for c in colunas}


def carregar_mapas(contagens, mascara=None, sistematicas: Mapping[str, Any] | None = None, *,
                   peso_linear_publico=None,
                   regiao: str | Callable | Any = "todos",
                   rotulos_regiao: Mapping[Any, str] | None = None,
                   nside: int | None = None,
                   nside_alvo: int | None = None,
                   reamostrar: bool = False,
                   coluna=None, hdu=1, coluna_pixel=None, ordenacao=None,
                   fpix_min: float = 0.2,
                   contagens_nao_inteiras: str = "erro",
                   contagens_ausentes: str = "zero",
                   moldes_constantes: str = "erro",
                   fpix_acima_de_um: str = "erro",
                   transformacoes: Mapping[str, Callable] | None = None,
                   verboso: bool = False) -> dict:
    """Lê contagens, fração de área e moldes e devolve o dicionário de `carregar_tabela`.

    Parâmetros principais
    ---------------------
    contagens      fonte do mapa de contagens de galáxias por pixel.
    mascara        fonte da fração de área observada (FRACAREA) em [0, 1]; uma máscara
                   binária 0/1 também serve. Se None, f_pix = 1 onde há contagens (com aviso).
    sistematicas   {nome: fonte} dos moldes, na ordem desejada. `colunas_da_tabela` monta
                   esse dicionário a partir de uma tabela com várias colunas.
    peso_linear_publico  fonte opcional de um peso de referência; NaN se não houver.
    regiao         rótulo único (str) para todos os pixels; ou função f(ra, dec, hpix) que
                   devolve um rótulo por pixel; ou fonte de um mapa de códigos numéricos,
                   traduzidos por `rotulos_regiao` ({código: nome}).
    nside          nside de fontes que não o declaram (tabelas parciais, arrays parciais).
    nside_alvo     nside do resultado; padrão = nside das contagens.
    reamostrar     se False, nside diferente entre fontes é erro; se True, as fontes são
                   levadas ao nside alvo com healpy.ud_grade (com aviso).
    coluna, hdu, coluna_pixel, ordenacao  padrões de leitura para todas as fontes; cada fonte
                   pode sobrescrever passando um dicionário (ver docstring do módulo).
                   ordenacao=None usa o cabeçalho ORDERING; sem ele, assume RING com aviso.
    fpix_min       mantém só pixels com f_pix > fpix_min (como em carregar_tabela).
    contagens_nao_inteiras  'erro' (padrão) ou 'arredondar' (com aviso).
    contagens_ausentes      para contagens dadas como tabela parcial: 'zero' trata pixels da
                   máscara que não aparecem na tabela como 0 galáxias; 'descartar' os remove.
                   NaN/UNSEEN explícitos são sempre "não observado" e removidos.
    moldes_constantes       'erro' (padrão) ou 'descartar' (com aviso).
    fpix_acima_de_um        o que fazer com f_pix > 1: 'erro' (padrão), 'cortar' (vira 1, com
                   aviso) ou 'manter' (com aviso). Frações estimadas por randoms passam um
                   pouco de 1 por ruído de Poisson (no DR9 público chegam a 1,04, e
                   carregar_tabela as mantém). Valores negativos são sempre erro.
    transformacoes {nome: função} aplicada ao molde depois da leitura (ex.: ivar → magnitude).
    verboso        imprime um resumo dos cortes.
    """
    if contagens_nao_inteiras not in ("erro", "arredondar"):
        raise ValueError("contagens_nao_inteiras deve ser 'erro' ou 'arredondar'.")
    if contagens_ausentes not in ("zero", "descartar"):
        raise ValueError("contagens_ausentes deve ser 'zero' ou 'descartar'.")
    if moldes_constantes not in ("erro", "descartar"):
        raise ValueError("moldes_constantes deve ser 'erro' ou 'descartar'.")
    if fpix_acima_de_um not in ("erro", "cortar", "manter"):
        raise ValueError("fpix_acima_de_um deve ser 'erro', 'cortar' ou 'manter'.")
    if not sistematicas:
        raise ValueError("Informe ao menos um molde de sistemática em `sistematicas` ({nome: fonte}).")
    if not isinstance(sistematicas, Mapping):
        raise TypeError("`sistematicas` deve ser um dicionário {nome: fonte}; "
                        "use colunas_da_tabela(arquivo, [...]) para várias colunas de um arquivo.")
    padroes = dict(coluna=coluna, hdu=hdu, coluna_pixel=coluna_pixel, ordenacao=ordenacao, nside=nside)

    # 1. leitura
    cont = _ler_fonte(contagens, "contagens", padroes)
    alvo = int(nside_alvo) if nside_alvo is not None else cont.nside
    _nside_valido(alvo, "nside_alvo")
    masc = _ler_fonte(mascara, "mascara", padroes) if mascara is not None else None
    moldes = {}
    for nome, f in sistematicas.items():
        moldes[str(nome)] = _ler_fonte(f, f"molde '{nome}'", padroes)
    peso = (_ler_fonte(peso_linear_publico, "peso_linear_publico", padroes)
            if peso_linear_publico is not None else None)
    reg_fonte = None
    if not isinstance(regiao, str) and not callable(regiao):
        reg_fonte = _ler_fonte(regiao, "regiao", padroes)

    # 2. nside consistente
    tipos = [(cont, "contagem"), (masc, "fracao"), *((m, "molde") for m in moldes.values()),
             (peso, "molde"), (reg_fonte, "rotulo")]
    diferentes = sorted({(p.rotulo, p.nside) for p, _ in tipos if p is not None and p.nside != alvo})
    if diferentes and not reamostrar:
        lista = "; ".join(f"{r}: nside={ns}" for r, ns in diferentes)
        raise ValueError(f"nside inconsistente: o alvo é {alvo}, mas {lista}. "
                         "Passe reamostrar=True para levar tudo ao alvo com healpy.ud_grade.")
    cont = _reamostrar(cont, alvo, "contagem")
    masc = _reamostrar(masc, alvo, "fracao") if masc is not None else None
    moldes = {k: _reamostrar(m, alvo, "molde") for k, m in moldes.items()}
    peso = _reamostrar(peso, alvo, "molde") if peso is not None else None
    reg_fonte = _reamostrar(reg_fonte, alvo, "rotulo") if reg_fonte is not None else None

    # 3. validações de valores
    n_todos = cont.valores
    if np.any(n_todos < 0):
        k = int(np.sum(n_todos < 0))
        raise ValueError(f"contagens: {k} pixels com contagem negativa (mínimo {n_todos.min():g}). "
                         "Contagens precisam ser ≥ 0; se o mapa é de sobredensidade δ, converta "
                         "para número de objetos.")
    frac = np.abs(n_todos - np.round(n_todos))
    if np.any(frac > 1e-6):
        k = int(np.sum(frac > 1e-6))
        if contagens_nao_inteiras == "erro":
            raise ValueError(f"contagens: {k} pixels com valor não inteiro (ex.: "
                             f"{n_todos[frac > 1e-6][0]:g}). Se o mapa já vem ponderado ou é "
                             "densidade, passe as contagens brutas; ou use "
                             "contagens_nao_inteiras='arredondar'.")
        _avisar(f"contagens: {k} pixels não inteiros arredondados.")
    if masc is not None:
        f = masc.valores
        neg, acima = f < -1e-6, f > 1 + 1e-6
        if np.any(neg) or (np.any(acima) and fpix_acima_de_um == "erro"):
            fora = neg | acima
            raise ValueError(f"mascara: {int(fora.sum())} pixels com fração de área fora de [0, 1] "
                             f"(mín {f.min():g}, máx {f.max():g}). Se é área em deg² ou número de "
                             "randoms, divida pela área do pixel/valor esperado antes; se é ruído "
                             "de randoms pouco acima de 1, use fpix_acima_de_um='cortar' ou 'manter'.")
        if np.any(acima):
            _avisar(f"mascara: {int(acima.sum())} pixels com f_pix > 1 (máx {f.max():g}) "
                    + ("cortados em 1." if fpix_acima_de_um == "cortar" else "mantidos."))
        masc.valores = np.clip(f, 0.0, 1.0 if fpix_acima_de_um == "cortar" else None)

    # 4. pegada: pixels com f_pix > fpix_min (ou com contagens, se não há máscara)
    if masc is not None:
        hpix = masc.hpix
        fpix = masc.valores
        n, achou = cont.buscar(hpix)
        if cont.tabela_parcial and contagens_ausentes == "zero":
            n[~achou] = 0.0
    else:
        _avisar("mascara não informada: f_pix = 1 em todos os pixels com contagens.")
        hpix, n = cont.hpix, cont.valores.copy()
        fpix = np.ones(len(hpix))
    corte = {"pixels na pegada": len(hpix)}
    ok = fpix > fpix_min
    corte[f"f_pix ≤ {fpix_min:g}"] = int(np.sum(~ok))
    sem_n = ~np.isfinite(n)
    corte["sem contagem"] = int(np.sum(sem_n & ok))
    ok &= ~sem_n

    colunas, nomes, faltas = [], [], []
    for nome, m in moldes.items():
        v, _ = m.buscar(hpix)
        if transformacoes and nome in transformacoes:
            with np.errstate(all="ignore"):
                v = np.asarray(transformacoes[nome](v), float)
        falta = ~np.isfinite(v) & ok
        if falta.any():
            corte[f"sem molde '{nome}'"] = int(falta.sum())
            faltas.append(f"{nome} ({int(falta.sum())})")
        colunas.append(v)
        nomes.append(nome)
    s = np.column_stack(colunas)
    sem_molde = ok & ~np.all(np.isfinite(s), axis=1)
    if sem_molde.any():
        _avisar(f"{int(sem_molde.sum())} pixels da pegada descartados por falta de algum molde: "
                + ", ".join(faltas))
    ok &= ~sem_molde

    ra_all, dec_all = hp.pix2ang(alvo, hpix, lonlat=True)
    if isinstance(regiao, str):
        rot = np.full(len(hpix), regiao, dtype=object)
    elif callable(regiao):
        rot = np.asarray(regiao(ra_all, dec_all, hpix), dtype=object)
        if rot.shape != hpix.shape:
            raise ValueError(f"regiao: a função devolveu forma {rot.shape}, esperava {hpix.shape}.")
    else:
        cod, achou = reg_fonte.buscar(hpix)
        corte["sem região"] = int(np.sum(ok & ~achou))
        ok &= achou
        rot = np.empty(len(hpix), dtype=object)
        cod_int = np.where(achou, cod, -1).astype(np.int64)
        for c in np.unique(cod_int[achou]):
            nome_r = rotulos_regiao.get(int(c), str(int(c))) if rotulos_regiao else str(int(c))
            rot[cod_int == c] = nome_r

    if not ok.any():
        raise ValueError("Nenhum pixel sobrou depois dos cortes: " +
                         ", ".join(f"{k}: {v}" for k, v in corte.items()) +
                         ". Confira nside, ordenação e se as fontes cobrem a mesma região.")

    # 5. moldes constantes
    sd = s[ok].std(0)
    const = [nomes[k] for k in range(len(nomes)) if not sd[k] > 0]
    if const:
        if moldes_constantes == "erro":
            raise ValueError(f"moldes constantes nos pixels válidos: {const}. Um molde sem variação "
                             "não informa nada e deixa a regressão degenerada; remova-o ou use "
                             "moldes_constantes='descartar'.")
        _avisar(f"moldes constantes descartados: {const}")
        manter = [k for k in range(len(nomes)) if nomes[k] not in const]
        s = s[:, manter]
        nomes = [nomes[k] for k in manter]
        if not nomes:
            raise ValueError("Todos os moldes eram constantes.")

    if peso is not None:
        pw, _ = peso.buscar(hpix[ok])
    else:
        pw = np.full(int(ok.sum()), np.nan)

    if verboso:
        print(f"nside={alvo}: {int(ok.sum())} pixels válidos de {len(hpix)}; "
              + "; ".join(f"{k}: {v}" for k, v in corte.items() if k != "pixels na pegada"))

    return dict(hpix=hpix[ok].astype(np.int64), n=np.rint(n[ok]).astype(np.int64),
                fpix=fpix[ok].astype(float), s=s[ok].astype(float), nomes=list(nomes),
                regiao=rot[ok], nside=alvo, area_pix_deg2=hp.nside2pixarea(alvo, degrees=True),
                peso_linear_publico=pw, ra=ra_all[ok], dec=dec_all[ok])
