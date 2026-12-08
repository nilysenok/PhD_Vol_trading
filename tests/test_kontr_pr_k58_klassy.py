"""K58: `razryv_otkr.porog_sigma` {klass, dlinnye, korotkie} и `razryv_otkr.cel_sigma` {klass, cel} — класс σ бумаги: σ (20 дней до D) строго больше медианы σ состава (включая саму) — `vysokaya`, иначе `nizkaya`.
Известные ответы: класс считается независимо (`kontr_pr_k57.sigma_ruchnaya` и сортировка), бумаги — 17 с разными историями (`kontr_pr_k58.AMP`: 8 малых σ, медианная, 8 больших)."""
import math
import statistics

import pytest

import kontr_pr_k58 as H
import kontr_pr_k56 as H56
import kontr_pr_k57 as H57

B = H.BUMAGI


def klassy_ruchnye(amp):
    """{тикер: 'vysokaya' | 'nizkaya' | None} в день 0 по независимой σ: медиана определённых σ (включая саму), строго больше медианы — vysokaya."""
    sig = {t: (H57.sigma_ruchnaya(H57.istoriya(a), H57.OKNO) if a > 0 else None) for t, a in ((t, amp.get(t, 0.01)) for t in B)}
    m = statistics.median([s for s in sig.values() if s is not None])
    return {t: (None if s is None else "vysokaya" if s > m + 1e-15 else "nizkaya") for t, s in sig.items()}


def plan_z(z, tikery=B):
    return {t: [("L", z)] for t in tikery}


def porog(klass, dl=1.8, kr=1.8, **kw):
    return H.pravila(porog_storon=H.PS, porog_sigma={"klass": klass, "dlinnye": dl, "korotkie": kr}, **kw)


def test_klassy_izvestny_i_srednyaya_bumaga_nizkaya():
    k = klassy_ruchnye(H.AMP)
    assert [t for t in B if k[t] == "vysokaya"] == list(H.VYS) and [t for t in B if k[t] == "nizkaya"] == list(H.NIZ) and B[8] in H.NIZ


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("klass,ozh", [("vysokaya", H.VYS), ("nizkaya", H.NIZ)])
def test_porog_sigma_snizhaet_porog_tolko_u_svoego_klassa(klass, ozh, e):
    """|z| = 2 < 2,5 (porog_storon): сделки только у бумаг класса klass (порог 1,8), у остальных — нет; бумага с σ ровно в медиане — `nizkaya` (строгое «больше»)."""
    x = H.baru(plan_z(2.0), porog(klass), es=(e,))
    assert H.storony(x, e) == {t: 1 for t in ozh}
    assert H.storony(H.baru(plan_z(2.0), H.pravila(porog_storon=H.PS), es=(e,)), e) == {}                      # контроль: без `porog_sigma` сделок нет


@pytest.mark.parametrize("e", [0, 1])
def test_porog_sigma_povyshaet_porog_u_svoego_klassa(e):
    """Порог класса выше `porog_storon` — сделки только у остальных: |z| = 2 при порогах 1,8 / 2,5 (nizkaya 3,0): сделки у `vysokaya` (порог 1,8 из `porog_storon`), у `nizkaya` — нет."""
    p = H.pravila(porog_storon={"dlinnye": 1.8, "korotkie": 1.8}, porog_sigma={"klass": "nizkaya", "dlinnye": 3.0, "korotkie": 3.0})
    assert H.storony(H.baru(plan_z(2.0), p, es=(e,)), e) == {t: 1 for t in H.VYS}


@pytest.mark.parametrize("e", [0, 1])
def test_porog_sigma_dlinnye_i_korotkie_nezavisimy(e):
    """Покупка (разрыв вниз) — порог `dlinnye` класса, продажа — `korotkie`: при 1,8 / 2,5 класс торгует только вниз."""
    p = porog("vysokaya", 1.8, 2.5)
    down, up = H.baru(plan_z(2.0), p, es=(e,)), H.baru(plan_z(-2.0), p, es=(e,))
    assert H.storony(down, e) == {t: 1 for t in H.VYS} and H.storony(up, e) == {}
    q = porog("vysokaya", 2.5, 1.8)
    assert H.storony(H.baru(plan_z(-2.0), q, es=(e,)), e) == {t: -1 for t in H.VYS} and H.storony(H.baru(plan_z(2.0), q, es=(e,)), e) == {}


@pytest.mark.parametrize("e", [0, 1])
def test_porog_sigma_deistvuet_na_ili(e):
    """Разрыв вверх при z = 2,0 (k полосы доходностей у крупных σ — больше 2,1): основное условие (z, порог 2,1) не выполнено, выполнено `ili` (polosa_doh, порог класса 2,1); у остальных порог 5 — сделок нет."""
    for t in H.VYS:
        a = H.AMP[t]
        cl = H57.istoriya(a)
        rr = [cl[i] / cl[i - 1] - 1.0 for i in range(len(cl) - 20, len(cl))]
        g = math.exp(2.0 * H56.sig20(cl)) - 1.0
        assert (g - statistics.mean(rr)) / statistics.stdev(rr) > 2.1 > 2.0                                  # известный ответ: polosa_doh выполнено, z — нет
    p = H.pravila(porog_storon={"dlinnye": 5.0, "korotkie": 5.0}, ili={"sila": "polosa_doh", "okno": 20, "porog": 2.0}, porog_sigma={"klass": "vysokaya", "dlinnye": 5.0, "korotkie": 2.1})
    assert H.storony(H.baru(plan_z(-2.0), p, es=(e,)), e) == {t: -1 for t in H.VYS}


@pytest.mark.parametrize("e", [0, 1])
def test_porog_sigma_mediana_po_opredelennym_sigmam(e):
    """У B[16] плоская история — σ не определена, в медиану не входит (16 значений: среднее σ_7 и σ_8); B[9] чуть выше медианной B[8] → B[8] теперь `vysokaya` (σ_8 > m), B[7] — нет."""
    amp = {**H.AMP, B[9]: 0.021, B[16]: 0.0}
    k = klassy_ruchnye(amp)
    assert k[B[16]] is None and k[B[8]] == "vysokaya" and k[B[7]] == "nizkaya"
    x = H.baru(plan_z(2.0), porog("vysokaya"), amp=amp, es=(e,))
    assert set(H.storony(x, e)) == {t for t in B if k[t] == "vysokaya"} and B[8] in H.storony(x, e)


@pytest.mark.parametrize("e", [0, 1])
def test_porog_sigma_maks_signalov_schitaet_po_porogam_klassa(e):
    """`maks_signalov` 8: сигналов по порогам класса 8 (`vysokaya`) — сделки есть; при 7 — ни одной (сигналы считаются по действующим порогам)."""
    assert len(H.storony(H.baru(plan_z(2.0), porog("vysokaya", maks_signalov=8), es=(e,)), e)) == 8
    assert H.storony(H.baru(plan_z(2.0), porog("vysokaya", maks_signalov=7), es=(e,)), e) == {}


# ---- cel_sigma ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def gross(a, x):
    """Известный доход сделки 'W' (бар 1 достигает цели 0,5): длинная, вход по открытию o, выход по U = o + x·(C(D−1) − o), если high бара 1 (U₀,₅ + 0,1) достаёт до него, иначе по закрытию дня (= o)."""
    o, cp = H.o_i_cp(a)
    u = o + 0.5 * (cp - o)
    U = o + x * (cp - o)
    return math.log(U / o) if u + 0.1 >= U else 0.0


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("klass,x,svoi", [("vysokaya", 0.25, H.VYS), ("nizkaya", 0.9, H.NIZ)])
def test_cel_sigma_tsel_po_klassu(klass, x, svoi, e):
    """Доход каждой сделки равен независимому ответу: у бумаг класса — цель x (0,25 — достигнута на баре 1; 0,9 — не достигнута, выход по закрытию), у остальных — `cel` 0,5."""
    p = H.pravila(cel_sigma={"klass": klass, "cel": x})
    got = H.pervye(H.baru({t: [("W", 3.0)] for t in B}, p, es=(e,)), e)
    assert set(got) == set(B)
    for t in B:
        assert got[t][2] == pytest.approx(gross(H.AMP[t], x if t in svoi else 0.5), rel=1e-9, abs=1e-12)
    assert any(got[t][2] != pytest.approx(gross(H.AMP[t], 0.5), rel=1e-9, abs=1e-12) for t in svoi)             # контроль: цель класса меняет результат


@pytest.mark.parametrize("e", [0, 1])
def test_cel_sigma_zapas_do_fakticheskoj_celi(e):
    """`zapas_do_celi` 3 %: у `vysokaya` цель 0,05 (запас 1,6…2,3 % — не проходит), у остальных 0,5 (проходит только медианная B[8]: 3,1 %); до общей цели прошли бы все `vysokaya` (16…23 %)."""
    plan = {t: [("L", 3.0)] for t in B}
    def zapas(t, x):
        o, cp = H.o_i_cp(H.AMP[t])
        return x * (cp - o) / o * 100.0
    ozh = {t for t in B if zapas(t, 0.05 if t in H.VYS else 0.5) >= 3.0}
    obshchaya = {t for t in B if zapas(t, 0.5) >= 3.0}
    assert ozh == {B[8]} and obshchaya == {B[8], *H.VYS}
    x = H.baru(plan, H.pravila(zapas_do_celi=3.0, cel_sigma={"klass": "vysokaya", "cel": 0.05}), es=(e,))
    assert set(H.storony(x, e)) == ozh


@pytest.mark.parametrize("e", [0, 1])
def test_cel_sigma_chislo_sdelok_ne_menyaetsya(e):
    p0, p1 = H.pravila(), H.pravila(cel_sigma={"klass": "vysokaya", "cel": 0.3})
    plan = {t: [("W", 3.0), ("L", 3.0)] for t in B}
    assert [len(H56.stroki(H.baru(plan, p, es=(e,)), e, t)) for p in (p0, p1) for t in B[:3]] == [2] * 6
