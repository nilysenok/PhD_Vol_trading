"""K58, честность: решение дня D (`porog_sigma`, `cel_sigma`, `kvantil`) известно к моменту входа — порча баров дня D после решения (при «закрытии t» — с бара 1, при «следующем баре» — с бара 2) и всех будущих дней
не меняет ни сделки (бар входа, сторона) дней ≤ D, ни отбор по `zapas_do_celi`; контроль: порча прошлого дня меняет решение."""
import pytest

import kontr_pr_k50 as T50
import kontr_pr_k56 as H56
import kontr_pr_k58 as H

B = H.BUMAGI
SEEDS = [11, 12, 13, 14, 15]
PLAN = {t: [("L", 2.0)] * 5 for t in B}
POLE = {"porog_storon": H.PS, "zapas_do_celi": 0.3, "porog_sigma": {"klass": "nizkaya", "dlinnye": 1.8, "korotkie": 1.8}, "cel_sigma": {"klass": "vysokaya", "cel": 0.3}}


def porcha(dni, k, bar, seed):
    return {t: T50.isportit(dd, k, bar, seed + j) for j, (t, dd) in enumerate(dni.items())}


def snimok(x, e, do_dnya):
    """{тикер: [(день, бар входа, сторона)]} по сделкам дней ≤ do_dnya."""
    return {t: [(int(r[0]) // H.NB - H.D0, int(r[0]), float(r[1])) for r in H56.stroki(x, e, t) if int(r[0]) // H.NB - H.D0 <= do_dnya] for t in B}


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("den", [0, 1, 3])
def test_chestnost_klassy_porcha_dnya_D_i_budushchego_ne_menyaet_reshenie(den, e, seed):
    dni = H.seriya(PLAN)
    p = H.pravila(**POLE)
    chisto = snimok(H56.baru(dni, p), e, den)
    isporcheno = snimok(H56.baru(porcha(dni, H.D0 + den, 1 + e, seed), p), e, den)
    assert chisto == isporcheno and sum(len(v) for v in chisto.values()) >= den + 1


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("ceny,tag", [(H.CENY + [101.5, 101.5, 100.0], "vverh"), (H.CENY + [98.5, 99.0, 100.0], "vniz")])
def test_chestnost_kvantil_porcha_dnya_D_i_budushchego_ne_menyaet_reshenie(ceny, tag, e, seed):
    """Решение дня 8 (разрыв ±1,5 %, p = 0,6 ≥ q 0,6) — по истории дней 3…7 и открытию дня 8; порча баров дня 8 с бара 1 + e и дней 9, 10 его не меняет."""
    from moex_volatility.kontr.pravila import razryv_otkr
    import kontr_pr_k49 as T49
    p = H.H53.pravila_s(**H.blok_kv(0.6, 0.6))
    dd = H.dni_cen(ceny)
    def reshenie(dni):
        return [(x[0], x[4]) for x in T49.sd(T49.ist(dni), p, e, modul=razryv_otkr) if x[0] // H.NB == 8]
    chisto = reshenie(dd)
    assert [s for _, s in chisto] == [-1 if tag == "vverh" else 1]
    assert reshenie(T50.isportit(dd, 8, 1 + e, seed)) == chisto


def test_chestnost_kontrol_porcha_proshlogo_dnya_menyaet_klass_i_reshenie():
    dni = H.seriya(PLAN)
    p = H.pravila(**POLE)
    chisto = snimok(H56.baru(dni, p), 0, 0)
    raznye = sum(snimok(H56.baru(porcha(dni, H.D0 - 3, 0, seed), p), 0, 0) != chisto for seed in SEEDS)
    assert raznye >= 1


def test_chestnost_kontrol_kvantil_porcha_istorii_menyaet_reshenie():
    from moex_volatility.kontr.pravila import razryv_otkr
    import kontr_pr_k49 as T49
    p = H.H53.pravila_s(**H.blok_kv(0.6, 0.6))
    dd = H.dni_cen(H.CENY + [101.5])
    chisto = [x[0] for x in T49.sd(T49.ist(dd), p, 0, modul=razryv_otkr) if x[0] // H.NB == 8]
    assert len(chisto) == 1
    raznye = sum([x[0] for x in T49.sd(T49.ist(T50.isportit(dd[:8], 3, 0, seed) + dd[8:]), p, 0, modul=razryv_otkr) if x[0] // H.NB == 8] != chisto for seed in SEEDS)
    assert raznye >= 1
