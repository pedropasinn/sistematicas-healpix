"""Testes do carregador genérico (src/entrada.py) com mapas sintéticos gravados em tmp_path."""
import healpy as hp
import numpy as np
import pytest
from astropy.io import fits

from src import entrada, espectro, metodos
from src.entrada import AvisoEntrada, carregar_mapas

NSIDE = 16
NPIX = hp.nside2npix(NSIDE)
CHAVES = {"hpix", "n", "fpix", "s", "nomes", "regiao", "nside", "area_pix_deg2",
          "peso_linear_publico", "ra", "dec"}


@pytest.fixture
def ceu():
    """Céu sintético: contagens de Poisson moduladas por dois moldes, máscara com buracos."""
    rng = np.random.default_rng(42)
    fpix = rng.uniform(0.0, 1.0, NPIX)
    fpix[: NPIX // 4] = hp.UNSEEN                     # um quarto do céu fora da pegada
    ebv = rng.gamma(2.0, 0.03, NPIX)
    prof = rng.normal(23.0, 0.3, NPIX)
    sel = np.clip(1 - 2 * (ebv - 0.06) + 0.3 * (prof - 23.0), 0.1, None)
    n = rng.poisson(30 * np.clip(fpix, 0, 1) * sel).astype(float)
    n[fpix == hp.UNSEEN] = hp.UNSEEN
    return dict(n=n, fpix=fpix, ebv=ebv, prof=prof)


def _esperado(ceu, fpix_min=0.2):
    ok = (ceu["fpix"] > fpix_min)
    return np.flatnonzero(ok)


def _gravar_completo(caminho, mapa, nest=False, **kw):
    hp.write_map(str(caminho), mapa, nest=nest, overwrite=True, dtype=np.float64, **kw)
    return caminho


def _gravar_tabela(caminho, colunas, cabecalho=None):
    cols = [fits.Column(name=k, array=np.asarray(v),
                        format="K" if np.asarray(v).dtype.kind in "iu" else "D")
            for k, v in colunas.items()]
    h = fits.BinTableHDU.from_columns(cols)
    for k, v in (cabecalho or {}).items():
        h.header[k] = v
    h.writeto(caminho, overwrite=True)
    return caminho


def _conferir_contrato(t):
    assert set(t) == CHAVES
    N = len(t["hpix"])
    assert t["hpix"].dtype == np.int64 and np.all(np.diff(t["hpix"]) > 0)
    assert t["n"].dtype == np.int64 and t["n"].shape == (N,)
    assert t["fpix"].shape == (N,) and t["s"].shape == (N, len(t["nomes"]))
    assert t["regiao"].dtype == object and t["regiao"].shape == (N,)
    assert t["peso_linear_publico"].shape == (N,)
    assert isinstance(t["nside"], int)
    assert t["area_pix_deg2"] == pytest.approx(hp.nside2pixarea(t["nside"], degrees=True))


# ------------------------------------------------------------------ ida e volta

def test_ida_e_volta_mapas_completos(tmp_path, ceu):
    arq = {k: _gravar_completo(tmp_path / f"{k}.fits", v) for k, v in ceu.items()}
    t = carregar_mapas(arq["n"], arq["fpix"], {"ebv": arq["ebv"], "prof": arq["prof"]})
    _conferir_contrato(t)
    h = _esperado(ceu)
    np.testing.assert_array_equal(t["hpix"], h)
    np.testing.assert_array_equal(t["n"], ceu["n"][h].astype(int))
    np.testing.assert_allclose(t["fpix"], ceu["fpix"][h])
    np.testing.assert_allclose(t["s"], np.column_stack([ceu["ebv"][h], ceu["prof"][h]]))
    assert t["nomes"] == ["ebv", "prof"]
    assert set(t["regiao"]) == {"todos"}
    assert np.isnan(t["peso_linear_publico"]).all()
    ra, dec = hp.pix2ang(NSIDE, h, lonlat=True)
    np.testing.assert_allclose(t["ra"], ra)
    np.testing.assert_allclose(t["dec"], dec)

    # arrays em memória dão o mesmo resultado
    u = carregar_mapas(ceu["n"], ceu["fpix"], {"ebv": ceu["ebv"], "prof": ceu["prof"]})
    for k in ("hpix", "n", "fpix", "s"):
        np.testing.assert_array_equal(t[k], u[k])


def test_nested_vira_ring(tmp_path, ceu):
    nest = {k: hp.reorder(v, r2n=True) for k, v in ceu.items()}
    arq = {k: _gravar_completo(tmp_path / f"{k}.fits", v, nest=True) for k, v in nest.items()}
    with pytest.warns(AvisoEntrada, match="NESTED"):
        t = carregar_mapas(arq["n"], arq["fpix"], {"ebv": arq["ebv"]})
    h = _esperado(ceu)
    np.testing.assert_array_equal(t["hpix"], h)
    np.testing.assert_allclose(t["s"][:, 0], ceu["ebv"][h])
    np.testing.assert_array_equal(t["n"], ceu["n"][h].astype(int))

    # array NESTED em memória, ordenação declarada
    with pytest.warns(AvisoEntrada, match="NESTED"):
        u = carregar_mapas(nest["n"], nest["fpix"], {"ebv": nest["ebv"]}, ordenacao="NESTED")
    np.testing.assert_array_equal(u["hpix"], h)


def test_tabela_parcial_com_hpxpixel(tmp_path, ceu):
    ceu["n"][_esperado(ceu)[:10]] = 0                 # alguns pixels bons sem galáxias
    h = np.flatnonzero(ceu["fpix"] != hp.UNSEEN)
    # contagens só nos pixels com galáxias (pixels vazios ausentes da tabela)
    tem = ceu["n"][h] > 0
    tab = _gravar_tabela(tmp_path / "tab.fits", {
        "HPXPIXEL": h.astype(np.int64), "FRACAREA": ceu["fpix"][h],
        "EBV": ceu["ebv"][h], "PROF": ceu["prof"][h], "PESO": 1 + ceu["ebv"][h]})
    cont = _gravar_tabela(tmp_path / "cont.fits", {"HPXPIXEL": h[tem], "NOBJ": ceu["n"][h][tem].astype(np.int64)},
                          cabecalho={"NSIDE": NSIDE, "ORDERING": "RING"})
    fontes = entrada.colunas_da_tabela(tab, ["EBV", "PROF"])
    t = carregar_mapas(cont, {"arquivo": tab, "coluna": "FRACAREA"}, fontes,
                       peso_linear_publico={"arquivo": tab, "coluna": "PESO"},
                       nside=NSIDE, ordenacao="RING")
    _conferir_contrato(t)
    e = _esperado(ceu)
    np.testing.assert_array_equal(t["hpix"], e)
    np.testing.assert_array_equal(t["n"], ceu["n"][e].astype(int))     # ausentes viraram 0
    np.testing.assert_allclose(t["peso_linear_publico"], 1 + ceu["ebv"][e])
    assert t["nomes"] == ["EBV", "PROF"]

    # 'descartar' remove os pixels sem linha na tabela de contagens
    u = carregar_mapas(cont, {"arquivo": tab, "coluna": "FRACAREA"}, fontes, nside=NSIDE,
                       ordenacao="RING", contagens_ausentes="descartar")
    assert (u["n"] > 0).all() and len(u["hpix"]) < len(t["hpix"])

    # colunas_da_tabela sem lista pega todas as numéricas menos a de pixel
    assert set(entrada.colunas_da_tabela(tab)) == {"FRACAREA", "EBV", "PROF", "PESO"}


def test_tabela_parcial_nested_e_sem_nside(tmp_path, ceu):
    h = np.flatnonzero(ceu["fpix"] != hp.UNSEEN)
    tab = _gravar_tabela(tmp_path / "tab.fits", {
        "PIXEL": hp.ring2nest(NSIDE, h).astype(np.int64), "N": ceu["n"][h],
        "F": ceu["fpix"][h], "EBV": ceu["ebv"][h]})
    with pytest.raises(ValueError, match="informe nside"):
        carregar_mapas({"arquivo": tab, "coluna": "N"}, None, {"e": {"arquivo": tab, "coluna": "EBV"}},
                       ordenacao="NESTED")
    with pytest.warns(AvisoEntrada, match="NESTED"):
        t = carregar_mapas({"arquivo": tab, "coluna": "N"}, {"arquivo": tab, "coluna": "F"},
                           {"e": {"arquivo": tab, "coluna": "EBV"}}, nside=NSIDE, ordenacao="NESTED")
    e = _esperado(ceu)
    np.testing.assert_array_equal(t["hpix"], e)
    np.testing.assert_allclose(t["s"][:, 0], ceu["ebv"][e])


def test_tupla_parcial_e_npy(tmp_path, ceu):
    h = np.flatnonzero(ceu["fpix"] != hp.UNSEEN)
    np.save(tmp_path / "ebv.npy", ceu["ebv"])
    t = carregar_mapas((h, ceu["n"][h]), (h, ceu["fpix"][h]), {"ebv": tmp_path / "ebv.npy"}, nside=NSIDE)
    e = _esperado(ceu)
    np.testing.assert_array_equal(t["hpix"], e)
    np.testing.assert_allclose(t["s"][:, 0], ceu["ebv"][e])


def test_coluna_de_mapa_completo_com_varios_campos(tmp_path, ceu):
    arq = tmp_path / "varios.fits"
    hp.write_map(str(arq), [ceu["ebv"], ceu["prof"]], column_names=["EBV", "PROF"],
                 overwrite=True, dtype=np.float64)
    t = carregar_mapas(ceu["n"], ceu["fpix"], {"p": {"arquivo": arq, "coluna": "PROF"}})
    np.testing.assert_allclose(t["s"][:, 0], ceu["prof"][_esperado(ceu)])
    with pytest.raises(ValueError, match="Colunas disponíveis"):
        carregar_mapas(ceu["n"], ceu["fpix"], {"p": {"arquivo": arq, "coluna": "NAO_EXISTE"}})


# ------------------------------------------------------------------ pixels inválidos e cortes

def test_unseen_e_nan_nos_moldes_saem(ceu):
    ebv = ceu["ebv"].copy()
    e = _esperado(ceu)
    ebv[e[:5]] = np.nan
    ebv[e[5:8]] = hp.UNSEEN
    with pytest.warns(AvisoEntrada, match="falta de algum molde"):
        t = carregar_mapas(ceu["n"], ceu["fpix"], {"ebv": ebv})
    np.testing.assert_array_equal(t["hpix"], e[8:])


def test_fpix_min_e_sem_mascara(ceu):
    t = carregar_mapas(ceu["n"], ceu["fpix"], {"ebv": ceu["ebv"]}, fpix_min=0.5)
    assert (t["fpix"] > 0.5).all()
    np.testing.assert_array_equal(t["hpix"], _esperado(ceu, 0.5))
    with pytest.warns(AvisoEntrada, match="mascara não informada"):
        u = carregar_mapas(ceu["n"], None, {"ebv": ceu["ebv"]})
    assert (u["fpix"] == 1).all() and len(u["hpix"]) == np.sum(ceu["n"] != hp.UNSEEN)


def test_regiao_por_funcao_e_por_mapa(ceu):
    f = lambda ra, dec, hpix: np.where(dec > 0, "norte", "sul")
    t = carregar_mapas(ceu["n"], ceu["fpix"], {"ebv": ceu["ebv"]}, regiao=f)
    assert set(t["regiao"]) == {"norte", "sul"}
    assert np.all((t["regiao"] == "norte") == (t["dec"] > 0))
    cod = np.where(np.arange(NPIX) % 2 == 0, 1.0, 2.0)
    u = carregar_mapas(ceu["n"], ceu["fpix"], {"ebv": ceu["ebv"]}, regiao=cod,
                       rotulos_regiao={1: "par", 2: "impar"})
    assert np.all((u["regiao"] == "par") == (u["hpix"] % 2 == 0))
    v = carregar_mapas(ceu["n"], ceu["fpix"], {"ebv": ceu["ebv"]}, regiao="des")
    assert set(v["regiao"]) == {"des"}


# ------------------------------------------------------------------ nside

def test_nside_inconsistente_da_erro(ceu):
    ebv_8 = hp.ud_grade(ceu["ebv"], 8)
    with pytest.raises(ValueError, match="nside inconsistente"):
        carregar_mapas(ceu["n"], ceu["fpix"], {"ebv": ebv_8})


def test_reamostrar_molde_e_contagens(ceu):
    ebv_8 = hp.ud_grade(ceu["ebv"], 8)
    with pytest.warns(AvisoEntrada, match="ud_grade"):
        t = carregar_mapas(ceu["n"], ceu["fpix"], {"ebv": ebv_8}, reamostrar=True)
    np.testing.assert_allclose(t["s"][:, 0], hp.ud_grade(ebv_8, NSIDE)[t["hpix"]])

    # degradar tudo para nside 8: contagens somam, fração é a média com ausentes = 0
    with pytest.warns(AvisoEntrada, match="degradado"):
        u = carregar_mapas(ceu["n"], ceu["fpix"], {"ebv": ceu["ebv"]}, nside_alvo=8,
                           reamostrar=True, fpix_min=0.0)
    assert u["nside"] == 8
    n0 = np.where(ceu["n"] == hp.UNSEEN, 0, ceu["n"])
    np.testing.assert_allclose(u["n"], hp.ud_grade(n0, 8, power=-2)[u["hpix"]])
    f0 = np.where(ceu["fpix"] == hp.UNSEEN, 0, ceu["fpix"])
    np.testing.assert_allclose(u["fpix"], hp.ud_grade(f0, 8)[u["hpix"]])
    assert u["n"].sum() == n0.sum()

    with pytest.raises(ValueError, match="refinar contagens"):
        carregar_mapas(hp.ud_grade(n0, 8, power=-2), hp.ud_grade(f0, 8), {"ebv": ceu["ebv"]},
                       nside_alvo=NSIDE, reamostrar=True)


# ------------------------------------------------------------------ valores inválidos

def test_contagens_negativas(ceu):
    n = ceu["n"].copy()
    n[_esperado(ceu)[0]] = -3
    with pytest.raises(ValueError, match="negativa"):
        carregar_mapas(n, ceu["fpix"], {"ebv": ceu["ebv"]})


def test_contagens_nao_inteiras(ceu):
    n = ceu["n"].copy()
    e = _esperado(ceu)
    n[e[0]] += 0.4
    with pytest.raises(ValueError, match="não inteiro"):
        carregar_mapas(n, ceu["fpix"], {"ebv": ceu["ebv"]})
    with pytest.warns(AvisoEntrada, match="arredondados"):
        t = carregar_mapas(n, ceu["fpix"], {"ebv": ceu["ebv"]}, contagens_nao_inteiras="arredondar")
    assert t["n"][0] == round(n[e[0]])


def test_fracao_fora_de_0_1(ceu):
    f = ceu["fpix"].copy()
    e = _esperado(ceu)
    f[e[0]] = 1.03
    with pytest.raises(ValueError, match="fora de \\[0, 1\\]"):
        carregar_mapas(ceu["n"], f, {"ebv": ceu["ebv"]})
    with pytest.warns(AvisoEntrada, match="cortados"):
        t = carregar_mapas(ceu["n"], f, {"ebv": ceu["ebv"]}, fpix_acima_de_um="cortar")
    assert t["fpix"].max() == 1.0
    with pytest.warns(AvisoEntrada, match="mantidos"):
        t = carregar_mapas(ceu["n"], f, {"ebv": ceu["ebv"]}, fpix_acima_de_um="manter")
    assert t["fpix"].max() == pytest.approx(1.03)
    f[e[1]] = -0.2
    with pytest.raises(ValueError, match="fora de"):
        carregar_mapas(ceu["n"], f, {"ebv": ceu["ebv"]}, fpix_acima_de_um="manter")
    f2 = ceu["fpix"].copy()
    f2[e] = f2[e] * 13.4                                # área em deg², não fração
    with pytest.raises(ValueError, match="área em deg"):
        carregar_mapas(ceu["n"], f2, {"ebv": ceu["ebv"]})


def test_molde_constante(ceu):
    c = np.full(NPIX, 7.0)
    with pytest.raises(ValueError, match="constantes"):
        carregar_mapas(ceu["n"], ceu["fpix"], {"ebv": ceu["ebv"], "c": c})
    with pytest.warns(AvisoEntrada, match="descartados"):
        t = carregar_mapas(ceu["n"], ceu["fpix"], {"ebv": ceu["ebv"], "c": c},
                           moldes_constantes="descartar")
    assert t["nomes"] == ["ebv"] and t["s"].shape[1] == 1


def test_erros_de_formato(tmp_path, ceu):
    with pytest.raises(ValueError, match="não é um mapa HEALPix completo"):
        carregar_mapas(np.ones(100), None, {"e": np.ones(100)})
    with pytest.raises(FileNotFoundError):
        carregar_mapas(tmp_path / "nao_existe.fits", None, {"e": ceu["ebv"]})
    with pytest.raises(ValueError, match="pixels repetidos"):
        carregar_mapas((np.array([1, 1, 2]), np.array([1., 2., 3.])), None,
                       {"e": ceu["ebv"]}, nside=NSIDE)
    with pytest.raises(ValueError, match="fora de"):
        carregar_mapas((np.array([1, NPIX + 5]), np.array([1., 2.])), None,
                       {"e": ceu["ebv"]}, nside=NSIDE)
    with pytest.raises(ValueError, match="ao menos um molde"):
        carregar_mapas(ceu["n"], ceu["fpix"], {})
    with pytest.raises(ValueError, match="Nenhum pixel"):
        carregar_mapas(ceu["n"], ceu["fpix"], {"e": ceu["ebv"]}, fpix_min=1.0)
    tab = _gravar_tabela(tmp_path / "t.fits", {"HPXPIXEL": np.arange(3), "A": np.ones(3), "B": np.ones(3)})
    with pytest.raises(ValueError, match="informe qual usar"):
        carregar_mapas(tab, None, {"e": ceu["ebv"]}, nside=NSIDE, ordenacao="RING")


# ------------------------------------------------------------------ compatibilidade com os consumidores

def test_saida_serve_para_metodos_e_espectro(ceu):
    t = carregar_mapas(ceu["n"], ceu["fpix"], {"ebv": ceu["ebv"], "prof": ceu["prof"]})
    dobras = np.arange(len(t["n"])) % 4
    F = metodos.prever_fora_da_dobra("linear", t["n"], t["fpix"], t["s"], dobras)
    assert F.shape == t["n"].shape and np.all(F > 0)
    assert np.sum(F * t["fpix"]) / np.sum(t["fpix"]) == pytest.approx(1.0)
    d = espectro.sobredensidade(t["n"], t["fpix"], 1 / F)
    cl = espectro.pseudo_cl(t["nside"], t["hpix"], d, t["fpix"])
    assert np.isfinite(cl).all()
    # a seleção injetada (EBV diminui, profundidade aumenta) aparece nos coeficientes
    f = metodos.ajustar_linear(t["n"], t["fpix"], t["s"])
    base = t["s"].mean(0)
    assert f(base[None] + [[0.05, 0]])[0] < f(base[None])[0] < f(base[None] + [[0, 0.3]])[0]
