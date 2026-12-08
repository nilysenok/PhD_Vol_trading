"""K58: новые поля работают вместе со всей базой AR01 — `ves.mnozhitel`, `ves.posle`, `ves.po_sigme`, `zapas_do_celi`, `porog_storon`, `zapret_korotkih`, `ili`, `maks_signalov`:
отбор сделок веса не зависит (те же сделки, что без `ves`), вес сделки дня 0 — 1, дня 1 — `koef` (день 0 убыточен; `mnozhitel` умножает позицию в общем счёте — `test_kontr_pr_k58_schet`),
запас считается до фактической цели, число сигналов — по порогам класса."""
import pytest

import kontr_pr_k56 as H56
import kontr_pr_k58 as H
import test_kontr_pr_k57_po_sigme as TS

B = H.BUMAGI
POSLE = {"ishod": "ubytok", "dnej": 1, "koef": 0.5}
ILI = {"sila": "polosa_doh", "okno": 20, "porog": 2.0}
PLAN = {t: [("L", 2.0), ("L", 2.0)] for t in B}
PS_NIZ = {"klass": "nizkaya", "dlinnye": 1.8, "korotkie": 1.8}


def zapas(t, x, z=2.0):
    o, cp = H.o_i_cp(H.AMP[t], z)
    return x * (cp - o) / o * 100.0


def baza(ves=None, storon=(2.5, 2.0), maks=17, **kw):
    """База AR01: `porog_storon`, `zapret_korotkih`, `ili` (polosa_doh), `maks_signalov`; kw — поля блока; при `ves` — вес."""
    return H.pravila(porog_storon={"dlinnye": storon[0], "korotkie": storon[1]}, zapret_korotkih=True, ili=ILI, maks_signalov=maks, **({"ves": ves} if ves else {}), **kw)


def dni_i_vesa(x, e):
    return {t: list(zip(H56.dni_sdelok(x, e, t), H56.vesa(x, e, t))) for t in B if len(H56.stroki(x, e, t))}


def proverit_s_vesom(pole, ozh0, e, mnozhitel, **kw):
    """Сделки с весом = сделки без веса; день 0 — ровно ozh0 с весом `mnozhitel`; день 1 — вес `mnozhitel · koef` (день 0 убыточен: результат каждой сделки −2 · комиссия)."""
    a = dni_i_vesa(H.baru(PLAN, baza({"mnozhitel": mnozhitel, "posle": POSLE}, **kw, **pole), es=(e,)), e)
    b = dni_i_vesa(H.baru(PLAN, baza(**kw, **pole), es=(e,)), e)
    assert {t: [d for d, _ in v] for t, v in a.items()} == {t: [d for d, _ in v] for t, v in b.items()}
    assert {t for t, v in a.items() if v[0][0] == 0} == ozh0 and all(v[0][1] == 1.0 for v in b.values())
    assert all(v[0] == (0, 1.0) for t, v in a.items() if t in ozh0)                      # прямой вызов блока: `ves.mnozhitel` умножает позицию в общем счёте (`test_kontr_pr_k58_schet`), вес дня — `koef`
    dni1 = [w for v in a.values() for d, w in v if d == 1]
    assert dni1 and all(w == 0.5 for w in dni1)


@pytest.mark.parametrize("e", [0, 1])
def test_porog_sigma_s_bazoj_AR01(e):
    """`nizkaya` — пороги 1,8 / 1,8, остальные 2,5 / 2,0; запас 1 % от цели 0,5: проходят из `nizkaya` только бумаги с запасом ≥ 1 % (B6, B7, B8); `maks_signalov` 9 — по порогам класса сигналов 9."""
    ozh0 = {t for t in H.NIZ if zapas(t, 0.5) >= 1.0}
    assert ozh0 == {B[6], B[7], B[8]}
    proverit_s_vesom({"zapas_do_celi": 1.0, "porog_sigma": PS_NIZ}, ozh0, e, 1.8, maks=9)


@pytest.mark.parametrize("e", [0, 1])
def test_cel_sigma_s_bazoj_AR01_zapas_do_fakticheskoj_celi(e):
    """Порог 1 %: у `vysokaya` цель 0,04 (запас 0,8…1,1 %), у остальных 0,5; сделки — те, у кого запас до фактической цели ≥ 1 %, они отличаются от результата с общей целью."""
    ozh0 = {t for t in B if zapas(t, 0.04 if t in H.VYS else 0.5) >= 1.0}
    obshchaya = {t for t in B if zapas(t, 0.5) >= 1.0}
    assert ozh0 != obshchaya and B[8] in ozh0 and len(ozh0 & set(H.VYS)) not in (0, len(H.VYS))
    proverit_s_vesom({"zapas_do_celi": 1.0, "cel_sigma": {"klass": "vysokaya", "cel": 0.04}}, ozh0, e, 1.0, storon=(1.8, 1.8))


@pytest.mark.parametrize("e", [0, 1])
def test_porog_sigma_i_cel_sigma_vmeste_s_po_sigme_i_posle(e):
    """`porog_sigma` + `cel_sigma` + `ves.po_sigme` + `ves.posle`: загрузка и счёт; сделки те же, что без `ves`; вес дня 0 = множитель по σ (независимо: `kontr_pr_k57`)."""
    pole = {"zapas_do_celi": 1.0, "porog_sigma": PS_NIZ, "cel_sigma": {"klass": "nizkaya", "cel": 0.6}}
    ves = {"mnozhitel": 1.0, "po_sigme": {"okno": 20, "znak": "obratno", "predel": 1.5}, "posle": POSLE}
    plan = {t: [("L", 2.0)] for t in B}
    a = dni_i_vesa(H.baru(plan, baza(ves, maks=9, **pole), es=(e,)), e)
    b = dni_i_vesa(H.baru(plan, baza(maks=9, **pole), es=(e,)), e)
    assert set(a) == set(b) and set(a) == {t for t in H.NIZ if zapas(t, 0.6) >= 1.0} and len(a) > 0
    for t in a:
        assert a[t][0][0] == 0 and a[t][0][1] == pytest.approx(TS.ozhidaemye(plan, H.AMP, "obratno", 1.5, t, 0), rel=1e-6)


@pytest.mark.parametrize("e", [0, 1])
def test_kvantil_s_bazoj_AR01_zapas_posle_zapret_korotkih_maks_signalov(e):
    """`ili = kvantil` при `porog_storon`, `zapas_do_celi`, `zapret_korotkih`, `ves.posle`, `maks_signalov` 17: 17 бумаг с одинаковыми ценами, разрыв вверх 1,5 % в день 8 (p = 0,6 ≥ q 0,6): короткие сделки у всех;
    запас до цели 0,5 · 1,5 / 101,5 ≈ 0,74 %: порог 0,7 — сделки есть, 0,8 — нет."""
    dni = {t: H.dni_cen(H.CENY + [101.5]) for t in B}
    def sdelki(zapas_x):
        p = H.T49.pravila(**{**H.BAZA_K, "okno": 5, "porog_storon": {"dlinnye": 50.0, "korotkie": 50.0}, "zapret_korotkih": True, "zapas_do_celi": zapas_x,
                             "ili": {"sila": "kvantil", "okno": 5, "porog_storon": {"dlinnye": 0.99, "korotkie": 0.6}}}, pr_kw={"ves": {"mnozhitel": 1.0, "posle": POSLE}})
        return H56.baru(dni, p, es=(e,))
    x = sdelki(0.7)
    assert all([int(r[0]) // H.NB for r in H56.stroki(x, e, t)] == [8] and H56.vesa(x, e, t) == [1.0] and int(H56.stroki(x, e, t)[0, 1]) == -1 for t in B)
    assert all(len(H56.stroki(sdelki(0.8), e, t)) == 0 for t in B)


@pytest.mark.parametrize("e", [0, 1])
def test_porog_sigma_maks_signalov_i_zapret_korotkih(e):
    """Сигналы вверх (короткие) у `vysokaya` по порогу класса 1,8 при `zapret_korotkih` (в 2015 запретов нет — короткие есть), `maks_signalov` 8 — ровно 8 сигналов: сделки есть."""
    plan = {t: [("L", -2.0)] for t in B}
    p = baza(storon=(2.5, 2.5), maks=8, porog_sigma={"klass": "vysokaya", "dlinnye": 1.8, "korotkie": 1.8})
    assert H.storony(H.baru(plan, p, es=(e,)), e) == {t: -1 for t in H.VYS}
