"""Ц43б: `ryad_signala` через движок `c_dvizhok.poschitat` (настоящее ядро, без заготовок): вход и результат по цене бумаги, фильтр объёма,
null = прежний счёт побитно, заглядывание, портфель ДОП6, бумажный прогон `otbor_bumag` с полем. Синтетика — март 2021 и январь 2021.

Проверки `prov_*` принимают модуль движка `Dm`: настоящий и мутанты (`test_c_c33_ryad_signala_mut.py`: М8 «цена по ряду», М9 «бумажный прогон без поля»).
Сценарий P2/E (из основного файла): B и C падают на 5 % на баре 8 (10:20 дня 2), A ходит 100 → 101,9: событие по ряду есть, по цене нет.
"""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_p = Path(__file__).with_name("test_c_c33_ryad_signala.py")
_spec = importlib.util.spec_from_file_location("c33_osnovnoj", _p)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
import c_dvizhok as D  # noqa: E402
import c_portfel as PF  # noqa: E402
import c_ryad_signala as RS  # noqa: E402
import c_signaly as SG  # noqa: E402
import c_variant as V  # noqa: E402

BAZA, R0, R1, P1, P2 = T.BAZA, T.R0, T.R1, T.P1, T.P2
OP_E = {**BAZA, "ryad_signala": R0}
OTKR_E = {"A": {9: 101.2, 11: 101.95}}  # вход — open бара 9 (10:30), выход по времени — open бара 11 (10:50)
LN_E = np.log(101.95 / 101.2) - 0.001  # результат сделки: ln(выход/вход) − 0,0005·(вход + выход)


def zagruzit_dvizhok(zamena):
    src = (T.SK / "c_dvizhok.py").read_text(encoding="utf-8")
    for staroe, novoe in zamena:
        assert src.count(staroe) == 1, staroe
        src = src.replace(staroe, novoe)
    m = types.ModuleType("c_dvizhok_kopiya")
    exec(compile(src, "c_dvizhok_kopiya", "exec"), m.__dict__)
    return m


def poz_a(r):
    p = r["pozicii"]
    return p[p["ticker"] == "A"]["poz"].to_numpy()


# ---------- 8. вход, объём, результат — по цене бумаги ----------

def prov_vhod_i_rezultat_po_cene(Dm):
    # Событие по ряду на баре 8 (10:20): x_A = ln 101 − ln 0,95 > R1 ряда (≈ ln 102,014); по цене A = 101 < 102 — пробоя цены нет.
    # Вход — open следующего бара 9 по ЦЕНЕ A = 101,2 (а не exp(x) ≈ 106,3); выход по времени (10:50) — open бара 11 = 101,95.
    # Комиссия 0,0005 за сторону: результат = ln(101,95/101,2) − 0,001 = LN_E. Позиция A: 1 на барах 9 и 10.
    r = Dm.poschitat(T.mk_rynok(P2, otkr=OTKR_E), OP_E, s_poziciyami=True)
    sd = r["sdelki"][r["sdelki"]["ticker"] == "A"]
    assert len(sd) == 1
    s = sd.iloc[0]
    assert (s["storona"], s["cena_vhoda"], s["cena_vyhoda"], s["barov"], s["prichina"]) == ("long", 101.2, 101.95, 2, "vremya")
    assert pd.Timestamp(s["vhod"]) == pd.Timestamp("2021-03-02 10:30") and pd.Timestamp(s["vyhod"]) == pd.Timestamp("2021-03-02 10:50")
    assert s["rezultat"] == pytest.approx(LN_E, abs=1e-12)
    np.testing.assert_array_equal(poz_a(r), [0] * 9 + [1, 1, 0])


def prov_filtr_obema_po_bumage(Dm):
    # filtr_obem 1,0: объём бара события (бар 8) ≥ 1,0 · obem_sr (1000). У A 500 (мало), у B и C 9000 → входа нет, хотя у остальных объём большой.
    # У A 2000 (достаточно), у B и C 1 → вход есть: объём остальных бумаг значения не имеет.
    op = {**OP_E, "filtr_obem": 1.0}
    malo = Dm.poschitat(T.mk_rynok(P2, otkr=OTKR_E, obem={"A": {8: 500.0}, "B": {8: 9000.0}, "C": {8: 9000.0}}), op, s_poziciyami=True)
    assert (poz_a(malo) == 0).all() and not (malo["sdelki"]["ticker"] == "A").any()
    mnogo = Dm.poschitat(T.mk_rynok(P2, otkr=OTKR_E, obem={"A": {8: 2000.0}, "B": {8: 1.0}, "C": {8: 1.0}}), op, s_poziciyami=True)
    np.testing.assert_array_equal(poz_a(mnogo), [0] * 9 + [1, 1, 0])


def test_vhod_i_rezultat_po_cene():
    prov_vhod_i_rezultat_po_cene(D)


def test_filtr_obema_po_obemu_bumagi():
    prov_filtr_obema_po_bumage(D)


def test_bez_polya_po_cene_sdelki_net():
    # Контроль к известному ответу: тот же рынок без поля — по цене пробоя нет, сделок у A нет (сделка выше — именно от ряда).
    r = D.poschitat(T.mk_rynok(P2, otkr=OTKR_E), BAZA, s_poziciyami=True)
    assert (poz_a(r) == 0).all()


def test_sdvig_menyaet_schet_v_dvizhke():
    # sdvig 1: индекс на момент раньше → на баре 8 индекс ещё без падения B и C (x_A = ln 101 < R1 ряда), событие приходит на бар 9: x = ln 101,5 − ln 0,95.
    r1 = D.poschitat(T.mk_rynok(P2, otkr=OTKR_E), {**BAZA, "ryad_signala": R1}, s_poziciyami=True)
    r0 = D.poschitat(T.mk_rynok(P2, otkr=OTKR_E), OP_E, s_poziciyami=True)
    np.testing.assert_array_equal(poz_a(r0), [0] * 9 + [1, 1, 0])
    np.testing.assert_array_equal(poz_a(r1), [0] * 10 + [1, 0])


# ---------- 9. null: побитно прежний счёт ----------

def test_null_schet_pobitno_prezhnij_i_novyj_kod_ne_zovetsya(monkeypatch):
    rynok = T.mk_rynok(P1)
    r_net = D.poschitat(rynok, BAZA, s_poziciyami=True)
    monkeypatch.setattr(RS, "ryady", lambda *a: pytest.fail("ряд посчитан при ryad_signala = null"))
    monkeypatch.setattr(SG, "sobytiya_ryada", lambda *a: pytest.fail("sobytiya_ryada вызвана при ryad_signala = null"))
    r_null = D.poschitat(rynok, {**BAZA, "ryad_signala": None}, s_poziciyami=True)
    assert r_net["hash"] == r_null["hash"]
    assert len(r_net["sdelki"]) > 0  # на P1 есть сделка по цене (иначе сравнение пусто)
    for k in ("dni", "sdelki", "pozicii"):
        pd.testing.assert_frame_equal(r_net[k], r_null[k], check_exact=True)


# ---------- 10. заглядывания нет (через движок) ----------

def test_zaglyadyvaniya_net_v_pozitsiyah():
    # Порча баров ВСЕХ бумаг (закрытия ×0,5, ×2 и чередование) с бара k не меняет позиции до k включительно: poz[t] зависит от баров ≤ t−1.
    for sd in (R0, R1):
        op = {**BAZA, "ryad_signala": sd}
        chist = D.poschitat(T.mk_rynok(P2), op, s_poziciyami=True)["pozicii"]
        assert chist["poz"].abs().sum() > 0  # на чистой ленте сделка есть (иначе проверка пуста)
        for k in range(1, 12):
            for f in ((0.5,), (2.0,), (0.6, 1.7)):
                r = D.poschitat(T.mk_rynok(T._isportit(P2, k, f)), op, s_poziciyami=True)["pozicii"]
                for tk in P2:
                    a, b = chist[chist["ticker"] == tk]["poz"].to_numpy(), r[r["ticker"] == tk]["poz"].to_numpy()
                    np.testing.assert_array_equal(b[:k + 1], a[:k + 1], err_msg=f"{tk} k={k} {sd}")


# ---------- 11. портфель ДОП6 ----------

def test_portfel_pole_v_zamene_dejstvuet_na_svoego_uchastnika():
    # Участник 1: ryad_signala; участник 2: {} (по цене). Доли 1/2: poz = (poz1 + poz2)/2.
    # P2: по ряду сделка есть, по цене нет → poz = 0,5 · poz_ряда, у соседа нули. P1: по цене сделка есть, по ряду нет → poz = 0,5 · poz_соседа.
    op = V.normalizovat({**BAZA, "portfel": [{"ryad_signala": R0}, {}]})
    assert sum("ryad_signala" in z for z in op["portfel"]) == 1 and "ryad_signala" not in op
    for zakr, est_ryad in ((P2, True), (P1, False)):
        rynok = T.mk_rynok(zakr)
        poz, _, _ = PF.schitat(rynok, op, D._odin)
        p_ryad, _, _ = D._odin(rynok, V.normalizovat({**BAZA, "ryad_signala": R0}))
        p_cena, _, _ = D._odin(rynok, V.normalizovat(BAZA))
        for tk in zakr:
            np.testing.assert_allclose(poz[tk], 0.5 * (p_ryad[tk] + p_cena[tk]), atol=1e-12, err_msg=tk)
        assert (p_ryad["A"] != 0).any() == est_ryad and (p_cena["A"] != 0).any() == (not est_ryad)
        assert (poz["A"] != 0).any()


def test_portfel_pole_v_obshchem_opisanii_u_vseh_uchastnikov():
    op = V.normalizovat({**BAZA, "ryad_signala": R0, "portfel": [{}, {"filtr_obem": 2.0}]})
    assert op["ryad_signala"] == R0 and all("ryad_signala" not in z for z in op["portfel"])
    assert all(u["ryad_signala"] == R0 for u in PF.uchastniki(op))
    poz, _, _ = PF.schitat(T.mk_rynok(P2), op, D._odin)
    p1, _, _ = D._odin(T.mk_rynok(P2), V.normalizovat({**BAZA, "ryad_signala": R0}))
    np.testing.assert_allclose(poz["A"], 0.5 * p1["A"], atol=1e-12)  # у второго участника объём 2,0 · obem_sr не набран: вход снят


def test_portfel_20_uchastnikov_schitaetsya():
    zameny = [{"ryad_signala": R0, "filtr_obem": 0.01 * (i + 1)} for i in range(20)]
    r = D.poschitat(T.mk_rynok(P2, otkr=OTKR_E), {**BAZA, "portfel": zameny}, s_poziciyami=True)
    p = poz_a(r)
    np.testing.assert_allclose(p, [0] * 9 + [1, 1, 0], atol=1e-12)  # все 20 берут то же событие: доли 1/20 в сумме дают 1


# ---------- 13. бумажный прогон otbor_bumag ----------

OTB = {"shag": "mesyac", "okno_mes": None, "min_mes": 1, "porog": 0.0}
ZAKR14 = {"A": P2["A"] + [101.9, 101.9], "B": P2["B"] + [47.5, 47.5], "C": P2["C"] + [19, 19]}


def dopusk_marta(Dm, op):
    r = Dm.poschitat(T.mk_rynok(ZAKR14, dni=T.DNI14, otkr=OTKR_E), op)
    tab = r["sluzhebnoe"]["otbor_bumag"]
    return tab[(tab["ticker"] == "A") & (tab["period_s"] == pd.Timestamp("2021-03-01"))]["summa"].iloc[0], tab


def prov_bumazhnyj_progon_s_polem(Dm):
    # Январь (дни 28.01, 29.01): по ряду A делает сделку (≈ +0,75 %) → сумма net января > 0 → в марте A допущена; без поля сделок нет → сумма 0 → не допущена (порог строгий).
    # Бумажный прогон должен считаться с полем: допуск A в марте — True и сумма ≈ ln(101,95/101,2) − 0,001 (+ ночной разрыв/внутридневное движение в net — ≈ 0).
    summa, tab = dopusk_marta(Dm, V.normalizovat({**OP_E, "otbor_bumag": OTB}))
    s_bez, tab_bez = dopusk_marta(Dm, V.normalizovat({**BAZA, "otbor_bumag": OTB}))
    dop = lambda t: bool(t[(t["ticker"] == "A") & (t["period_s"] == pd.Timestamp("2021-03-01"))]["dopushchena"].iloc[0])
    assert summa == pytest.approx(LN_E, abs=0.02) and summa > 0.0
    assert dop(tab) is True and dop(tab_bez) is False and s_bez == 0.0
    assert not tab.equals(tab_bez)  # состав допуска различается с полем и без поля


def test_bumazhnyj_progon_schitaetsya_s_polem():
    prov_bumazhnyj_progon_s_polem(D)


# ---------- М8, М9: мутанты движка (используются в _mut) ----------

M8 = ('return _mod("c_ispolnenie").pozicii(self.r, op_k, sob, zapret=zapret, granicy=granicy)',
      'xs = _mod("c_ryad_signala").ryady(self.r, 0)\n'
      '        r = {**self.r, "bary": {t: b.assign(open=np.exp(xs[t]), close=np.exp(xs[t])) for t, b in self.r["bary"].items()}}\n'
      '        return _mod("c_ispolnenie").pozicii(r, op_k, sob, zapret=zapret, granicy=granicy)')
M9 = ('opb = _mod("c_variant").normalizovat(ob.bumazhnoe(op))',
      'opb = _mod("c_variant").normalizovat({k: v for k, v in ob.bumazhnoe(op).items() if k != "ryad_signala"})')
