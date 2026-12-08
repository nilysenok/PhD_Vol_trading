"""K59, честность: вес и решение дня D (`ves.tormoz`, `otrasl_odin`, `vchera_obem`) известны к моменту входа — порча баров дня D после решения (при «закрытии t» — с бара 1, при «следующем баре» — с бара 2)
и всех будущих дней не меняет ни веса сделок дней ≤ D, ни отбор (бар входа, сторона) дней ≤ D; контроль: порча прошлого дня меняет решение."""
import pytest

import kontr_pr_k50 as T50
import kontr_pr_k51 as T
import kontr_pr_k56 as H56
import kontr_pr_k59 as H

B = H.BUMAGI
SEEDS = [21, 22, 23, 24, 25]
PLAN = H.plan_n(["L", "L", "W", "L", "L", "L", "W", "L"])


def porcha(dni, k, bar, seed, tikery=None):
    return {t: (T50.isportit(dd, k, bar, seed + j) if tikery is None or t in tikery else dd) for j, (t, dd) in enumerate(dni.items())}


def snimok(x, e):
    """{тикер: [(бар входа, сторона)]} сделок дней ≤ D = 24 (у сделок после D решения уже принимаются по испорченным барам — они не сравниваются)."""
    return {t: [(int(r[0]), float(r[1])) for r in H56.stroki(x, e, t) if int(r[0]) // H.NB <= 24] for t in B}


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("den", [0, 1, 3, 5])
def test_tormoz_porcha_dnya_D_i_budushchego_ne_menyaet_vesa_dnej_do_D(den, e, seed):
    dni = H56.seriya(PLAN)
    p = H56.p_ves(H.ves_t(0.15, 0.5), maks_signalov=5)
    chisto = H.baru(dni, p)
    isporcheno = H.baru(porcha(dni, H.D0 + den, 1 + e, seed), p)
    tr = [i for i, r in enumerate(H56.stroki(chisto, e, "AFLT")) if int(r[0]) // H.NB - H.D0 <= den]
    k = len(tr)
    assert k == len([r for r in H56.stroki(isporcheno, e, "AFLT") if int(r[0]) // H.NB - H.D0 <= den]) and k >= 1
    assert H.vesa(chisto, e, "AFLT")[:k] == H.vesa(isporcheno, e, "AFLT")[:k]
    assert [r[:2].tolist() for r in H56.stroki(chisto, e, "AFLT")[:k]] == [r[:2].tolist() for r in H56.stroki(isporcheno, e, "AFLT")[:k]]


@pytest.mark.parametrize("e", [0, 1])
def test_tormoz_kontrol_proshlyj_den_menyaet_ves(e):
    """Контроль: убыток дня 1 (до D = 2) меняет вес дня 2 — порча в этом смысле заметна."""
    dni = H56.seriya(PLAN)
    p = H56.p_ves(H.ves_t(0.15, 0.5), maks_signalov=5)
    chisto = H.vesa(H.baru(dni, p), e, "AFLT")
    isporcheno = H.vesa(H.baru(porcha(dni, H.D0 + 1, 0, 31), p), e, "AFLT")
    assert chisto != isporcheno


def rasshirit(dni, n=2):
    """Дни `dni17` и n плоских будущих дней."""
    return {t: dd + [[(100.0,) * 4] * 12] * n for t, dd in dni.items()}


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("pole", [{"otrasl_odin": {"gruppy": "otrasli", "porog": 1.0, "rezhim": "odin"}}, {"otrasl_odin": {"gruppy": "otrasli", "porog": 1.0, "rezhim": "vmeste"}}], ids=["odin", "vmeste"])
def test_otrasl_odin_porcha_dnya_D_i_budushchego_ne_menyaet_reshenie(pole, e, seed):
    dni = rasshirit(T.dni17({"LKOH": -3.0, "NVTK": -2.0, "SBER": -3.0, "AFLT": 2.5}))
    p = T.pravila(**pole)
    chisto = snimok(H.baru(dni, p), e)
    assert any(chisto.values()) and (pole["otrasl_odin"]["rezhim"] == "vmeste" or sum(map(len, chisto.values())) >= 2)
    assert snimok(H.baru(porcha(dni, 24, 1 + e, seed), p), e) == chisto


@pytest.mark.parametrize("e", [0, 1])
def test_otrasl_odin_kontrol_porcha_soseda_vchera_menyaet_reshenie(e):
    dni = rasshirit(T.dni17({"LKOH": -3.0, "NVTK": -1.2}))
    p = T.pravila(otrasl_odin={"gruppy": "otrasli", "porog": 1.0, "rezhim": "odin"})
    chisto = snimok(H.baru(dni, p), e)
    assert chisto["LKOH"] == [] and chisto["NVTK"] == []                                   # NVTK даёт повтор: LKOH не торгует
    dni2 = {**dni, "NVTK": [*dni["NVTK"][:23], [(100.0,) * 4] * 12, *dni["NVTK"][24:]]}   # вчерашнее закрытие NVTK ниже → z соседа меняется
    assert snimok(H.baru(dni2, p), e) != chisto


def obem_f(x, y):
    return lambda t, i, b: float(10 + i) if i < 23 else (x if i == 23 else y)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("vob,x", [({"okno": 20, "maks": 1.5}, 33.0), ({"okno": 20, "min": 1.5}, 34.0)], ids=["maks", "min"])
def test_vchera_obem_porcha_dnya_D_i_budushchego_ne_menyaet_reshenie(vob, x, e, seed):
    dni = rasshirit(T.dni17({"AFLT": -3.0, "LKOH": -3.0, "SBER": 3.0}))
    p = T.pravila(vchera_obem=vob)
    kolva = lambda dd, y: snimok(T.baru17(T.istochnik(dd, obem_f(x, y)), p), e)
    chisto = kolva(dni, 1000.0)
    assert any(chisto.values())
    assert kolva(porcha(dni, 24, 1 + e, seed), 1.0) == chisto == kolva(dni, 1e9)
