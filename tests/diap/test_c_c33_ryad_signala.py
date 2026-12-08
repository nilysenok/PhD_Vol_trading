"""Ц43б: поле `ryad_signala` (ДОП8) — синтетика с известным ответом; ответы посчитаны руками в комментариях (L = ln 1,1).

Проверки `prov_*` принимают модуль `RS` (c_ryad_signala): тот же код гоняется на настоящем модуле и на мутантах
(`test_c_c33_ryad_signala_mut.py`). Модули для мутантов грузятся из ТЕКСТА файла (`zagruzit`), код реализации не меняется.
Бары — только синтетика (март 2021), в сеть и к `cel/` тест не ходит.
"""
import glob
import json
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SK = Path(os.environ.get("C_DIAP_SKRIPTY") or Path(__file__).resolve().parents[2] / "scripts/diap")
sys.path.insert(0, str(SK))
import c_portfel as PF  # noqa: E402
import c_ryad_signala as RS  # noqa: E402
import c_signaly as SG  # noqa: E402
import c_variant as V  # noqa: E402
import luchshij_c_tekst as TX  # noqa: E402

L = math.log(1.1)
R0, R1 = {"indeks": "ostalnye16", "sdvig": 0}, {"indeks": "ostalnye16", "sdvig": 1}
BAZA = {"strategiya": "S5", "tf": "M10", "rezhim": "proboj", "storony": "long", "urovni": ["R1"], "podtverzhdenie": True,
        "okno_vhoda": ["10:00", "17:00"], "vremya_vyhoda": "10:50", "vyhod_uroven": False}
OP_R1 = V.normalizovat({**BAZA, "ryad_signala": R0})
KARTOCHKI = Path(__file__).resolve().parents[2] / "docs/plany/diap/kartochki"


def zagruzit(imya="c_ryad_signala", zamena=()):
    """Модуль из текста файла с заменами (каждая — ровно одно вхождение)."""
    src = (SK / f"{imya}.py").read_text(encoding="utf-8")
    for staroe, novoe in zamena:
        assert src.count(staroe) == 1, staroe
        src = src.replace(staroe, novoe)
    m = types.ModuleType(imya + "_kopiya")
    exec(compile(src, imya + "_kopiya", "exec"), m.__dict__)
    return m


# ---------- синтетические рынки ----------

def mini(zakr, momenty=None, setka=None):
    """Рынок только для ряда: `zakr` бумага -> закрытия; `momenty` бумага -> индексы сетки баров (по умолчанию подряд); сетка — строки времени."""
    setka = pd.DatetimeIndex(setka or [f"2021-03-01 10:{10 * i:02d}" for i in range(max(len(c) for c in zakr.values()))])
    bary = {}
    for t, c in zakr.items():
        i = np.array((momenty or {}).get(t, range(len(c))), np.int64)
        bary[t] = pd.DataFrame({"close": np.array(c, float), "i_setki": i, "vremya": setka[i], "den": setka[i].normalize()})
    return {"bumagi": list(zakr), "bary": bary, "setka": setka}


def klass(h, l, c, idn):
    """Классические уровни по H, L, C предыдущего дня (своя реализация теста): S2, S1, P, R1, R2; первый день — NaN."""
    u = {k: np.full(len(c), np.nan) for k in ("S2", "S1", "P", "R1", "R2")}
    for k in range(1, int(idn.max()) + 1):
        H, Lo, C = h[idn == k - 1].max(), l[idn == k - 1].min(), c[idn == k - 1][-1]
        P, m = (H + Lo + C) / 3.0, idn == k
        u["S2"][m], u["S1"][m], u["P"][m], u["R1"][m], u["R2"][m] = P - (H - Lo), 2 * P - H, P, 2 * P - Lo, P + (H - Lo)
    return u


DNI12 = [("2021-03-01", 6), ("2021-03-02", 6)]
DNI14 = [("2021-01-28", 6), ("2021-01-29", 6), ("2021-03-01", 2)]


def mk_rynok(zakr, dni=DNI12, otkr=None, obem=None):
    """Рынок для движка: 10-минутные бары дней `dni` с 10:00; open[t] = close[t−1] (если не задан в `otkr`: бумага -> {бар: цена}),
    high/low = по open и close, volume 1000 (`obem`: бумага -> {бар: объём}), atr 1, obem_sr 1000, уровни S2…R2 — классика по прошлому дню."""
    vr, idn = [], []
    for k, (d, n) in enumerate(dni):
        vr += [pd.Timestamp(d) + pd.Timedelta(hours=10, minutes=10 * i) for i in range(n)]
        idn += [k] * n
    t, idn = pd.DatetimeIndex(vr), np.array(idn)
    N, bary = len(t), {}
    for tk, c in sorted(zakr.items()):
        c = np.array(c, float)
        o = np.concatenate([[c[0]], c[:-1]])
        for i, v in (otkr or {}).get(tk, {}).items():
            o[i] = v
        h, lo, vol = np.maximum(o, c), np.minimum(o, c), np.full(N, 1000.0)
        for i, v in (obem or {}).get(tk, {}).items():
            vol[i] = v
        d = {"vremya": t, "den": t.normalize(), "open": o, "high": h, "low": lo, "close": c, "volume": vol, "atr": np.ones(N),
             "obem_sr": np.full(N, 1000.0), "i_setki": np.arange(N), "i_dnya": idn, **klass(h, lo, c, idn)}
        bary[tk] = pd.DataFrame(d)
    return {"bumagi": sorted(zakr), "bary": bary, "setka": t, "dni": pd.DatetimeIndex(t.normalize().unique()), "tf": "M10", "klyuch": "c33"}


DEN1 = {"A": [100, 102, 98, 101, 100, 100], "B": [50.0] * 6, "C": [20.0] * 6}  # день 1: двигается только A (индекс B и C равен нулю)
# Сценарий P1: пробой по цене, по ряду нет (B и C растут вместе с A на 5 % на баре 9: x_A = ln 105 − ln 1,05 = ln 100).
P1 = {"A": DEN1["A"] + [100, 100, 101, 105, 106, 106], "B": DEN1["B"] + [50, 50, 50, 52.5, 52.5, 52.5], "C": DEN1["C"] + [20, 20, 20, 21, 21, 21]}
# Сценарий P2/E: пробоя по цене нет (A ≤ 101,9 < R1 цены = 102), по ряду есть (B и C падают на 5 % на баре 8: x_A = ln 101 − ln 0,95 > R1 ряда).
P2 = {"A": DEN1["A"] + [100, 100, 101, 101.5, 101.8, 101.9], "B": DEN1["B"] + [50, 50, 47.5, 47.5, 47.5, 47.5],
      "C": DEN1["C"] + [20, 20, 19, 19, 19, 19]}


def sobytiya_rynka(RSm, rynok, tk, op=OP_R1, sdvig=0):
    return RSm.sobytiya(rynok["bary"][tk], op, RSm.ryady(rynok, sdvig)[tk], SG.IUR)


# ---------- проверки по поведению (на модуле RS) ----------

def prov_izvestnyj_ryad(RSm):
    # Три бумаги, 4 момента. Закрытия A: 100,110,121,121; B: 50,50,55,55; C: 10,11,11,12,1. Изменения ln: A: −,L,L,0; B: −,0,L,0; C: −,L,0,L.
    # Индекс бумаги — накопленное среднее изменений остальных двух: A: 0, L/2, L, 1,5L; B: 0, L, 1,5L, 2L; C: 0, L/2, 1,5L, 1,5L.
    # x = ln close − индекс: A = a+[0, L/2, L, L/2]; B = b+[0, −L, −L/2, −L]; C = c+[0, L/2, −L/2, L/2]; a = ln 100, b = ln 50, c = ln 10.
    r = mini({"A": [100, 110, 121, 121], "B": [50, 50, 55, 55], "C": [10, 11, 11, 12.1]})
    a, b, c = math.log(100), math.log(50), math.log(10)
    x = RSm.ryady(r, 0)
    np.testing.assert_allclose(x["A"], a + np.array([0, L / 2, L, L / 2]), atol=1e-12)
    np.testing.assert_allclose(x["B"], b + np.array([0, -L, -L / 2, -L]), atol=1e-12)
    np.testing.assert_allclose(x["C"], c + np.array([0, L / 2, -L / 2, L / 2]), atol=1e-12)


def prov_sdvig(RSm):
    # sdvig 1: индекс на момент раньше (до первого — 0): A: 0,0,L/2,L; B: 0,0,L,1,5L; C: 0,0,L/2,1,5L.
    # x1: A = a+[0, L, 1,5L, L]; B = b+[0, 0, 0, −L/2]; C = c+[0, L, L/2, L/2]. sdvig 0 и 1 дают разные ряды.
    r = mini({"A": [100, 110, 121, 121], "B": [50, 50, 55, 55], "C": [10, 11, 11, 12.1]})
    a, b, c = math.log(100), math.log(50), math.log(10)
    x1 = RSm.ryady(r, 1)
    np.testing.assert_allclose(x1["A"], a + np.array([0, L, 1.5 * L, L]), atol=1e-12)
    np.testing.assert_allclose(x1["B"], b + np.array([0, 0, 0, -L / 2]), atol=1e-12)
    np.testing.assert_allclose(x1["C"], c + np.array([0, L, L / 2, L / 2]), atol=1e-12)
    assert not np.allclose(x1["A"], RSm.ryady(r, 0)["A"])
    with pytest.raises(ValueError):
        RSm.ryady(r, 2)


def prov_bumaga_ne_v_svoem_indekse(RSm):
    # Берём прежний пример, но закрытие A на моменте 2: 130 вместо 121 (A: 100,110,130,121). Изменение A: на моменте 2 ln(130/110), на 3 ln(121/130).
    # x_A: индекс A не зависит от A → x_A отличается ровно на ln(130/121) на моменте 2 и больше нигде. Индекс B и C включает A:
    # на моменте 2 среднее для B вырастает на ln(130/121)/2, на моменте 3 накопленные изменения A снова равны (130→121 гасит): x_B[3] прежний.
    r0 = mini({"A": [100, 110, 121, 121], "B": [50, 50, 55, 55], "C": [10, 11, 11, 12.1]})
    r1 = mini({"A": [100, 110, 130, 121], "B": [50, 50, 55, 55], "C": [10, 11, 11, 12.1]})
    x0, x1 = RSm.ryady(r0, 0), RSm.ryady(r1, 0)
    d = math.log(130 / 121)
    np.testing.assert_allclose(x1["A"] - x0["A"], [0, 0, d, 0], atol=1e-12)
    np.testing.assert_allclose(x1["B"] - x0["B"], [0, 0, -d / 2, 0], atol=1e-12)
    np.testing.assert_allclose(x1["C"] - x0["C"], [0, 0, -d / 2, 0], atol=1e-12)


def prov_propusk_bara(RSm):
    # A без бара на моменте 2 (бары на 0, 1, 3: 100, 110, 133,1); B: 50 везде; C: 10,10,11,11 (изменение L на моменте 2).
    # Индекс B (A, C): м1 (L+0)/2 = L/2; м2 — A нет, только C: L; м3 — изменение A от её прошлого бара ln(133,1/110) = 2L, C 0 → L.
    # Накопленный: 0, L/2, 1,5L, 2,5L → x_B = b − то же. Индекс A: 0, 0, L/2 (только C, B=0), L/2: x_A = a+[0, L, 3L − L/2].
    # Индекс C (A, B): м1 L/2; м2 — A нет, только B: 0; м3: (2L+0)/2 = L → 0, L/2, L/2, 1,5L.
    r = mini({"A": [100, 110, 133.1], "B": [50.0] * 4, "C": [10, 10, 11, 11]}, momenty={"A": [0, 1, 3]})
    a, b, c = math.log(100), math.log(50), math.log(10)
    x = RSm.ryady(r, 0)
    np.testing.assert_allclose(x["B"], b - np.array([0, L / 2, 1.5 * L, 2.5 * L]), atol=1e-12)
    np.testing.assert_allclose(x["A"], a + np.array([0, L, 2.5 * L]), atol=1e-12)
    np.testing.assert_allclose(x["C"], c + np.array([0, 0, L, L]) - np.array([0, L / 2, L / 2, 1.5 * L]), atol=1e-12)


def prov_pervoe_izmenenie(RSm):
    # Ц43в (П23, ошибка 1): у первого бара бумаги изменения нет — бумага в среднее этого момента НЕ входит (не «ноль»).
    # A стартует позже: бары на моментах 1, 2 (100, 110); B: 50, 50, 55 (моменты 0..2); C: 10, 11, 11.
    # Изменения ln: A: [м1 —, м2 L]; B: [—, 0, L]; C: [—, L, 0]. Индекс B (A, C): м1 — A первая (не входит), C: L → L (с нулём A было бы L/2);
    # м2: (L + 0)/2 = L/2 → накоплено 0, L, 1,5L; x_B = b + [0, 0, L] − [0, L, 1,5L] = b + [0, −L, −L/2].
    # Индекс C (A, B): м1 — только B: 0 (A не входит); м2: (L + L)/2 = L → 0, 0, L; ln close C = c + [0, L, L]; x_C = c + [0, L, L] − [0, 0, L] = c + [0, L, 0].
    # Индекс A (B, C): м1: (0 + L)/2 = L/2; м2: (L + 0)/2 = L/2 → 0, L/2, L; x_A (м1, м2) = a + [−L/2, 0] (ln 110 = a + L).
    r = mini({"A": [100, 110], "B": [50, 50, 55], "C": [10, 11, 11]}, momenty={"A": [1, 2]})
    a, b, c = math.log(100), math.log(50), math.log(10)
    x = RSm.ryady(r, 0)
    np.testing.assert_allclose(x["B"], b + np.array([0, -L, -L / 2]), atol=1e-12)
    np.testing.assert_allclose(x["C"], c + np.array([0, L, 0]), atol=1e-12)
    np.testing.assert_allclose(x["A"], a + np.array([-L / 2, 0]), atol=1e-12)


def prov_noch(RSm):
    # Моменты: день 1 — 10:00, 10:10; день 2 — 10:00. A: 100, 100, 110; B и C — 50 и 10 без движения. Изменение A через ночь (100 → 110, L)
    # входит в индекс B и C в момент первого бара дня 2: индекс B = (L + 0)/2 = L/2 → x_B = b − [0, 0, L/2]. Индекс A — нули: x_A = ln close A.
    r = mini({"A": [100, 100, 110], "B": [50.0] * 3, "C": [10.0] * 3}, setka=["2021-03-01 10:00", "2021-03-01 10:10", "2021-03-02 10:00"])
    x = RSm.ryady(r, 0)
    np.testing.assert_allclose(x["B"], math.log(50) - np.array([0, 0, L / 2]), atol=1e-12)
    np.testing.assert_allclose(x["A"], np.log([100, 100, 110]), atol=1e-12)


def prov_urovni_proshlogo_dnya(RSm):
    # x по дням: день 1 [1, 3, 2]: H=3 (максимум), L=1 (минимум), C=2 (последнее), P=2; S3 = L−2(H−P) = −1; S2 = P−(H−L) = 0; S1 = 2P−H = 1; R1 = 2P−L = 3;
    # R2 = P+(H−L) = 4; R3 = H+2(P−L) = 5. День 2 [2,5, 3, 3,5, 4, 2, 3,5]: H=4, L=2, C=3,5, P = 19/6; R1 дня 3 = 2P−L = 13/3.
    # Первый день — уровней нет (NaN); уровни дня постоянны на всех его барах и не зависят от значений этого же дня.
    den = pd.DatetimeIndex(["2021-03-01"] * 3 + ["2021-03-02"] * 6 + ["2021-03-03"] * 2)
    x = np.array([1, 3, 2, 2.5, 3, 3.5, 4, 2, 3.5, 0, 0], float)
    m = RSm.urovni_ryada(pd.DataFrame({"den": den}), x)
    assert m.shape == (11, 7) and np.isnan(m[:3]).all()
    np.testing.assert_allclose(m[3:9], np.tile([-1, 0, 1, 2, 3, 4, 5], (6, 1)), atol=1e-12)
    P3 = (4 + 2 + 3.5) / 3
    np.testing.assert_allclose(m[9], [2 - 2 * (4 - P3), P3 - 2, 2 * P3 - 4, P3, 2 * P3 - 2, P3 + 2, 4 + 2 * (P3 - 2)], atol=1e-12)
    np.testing.assert_allclose(m[9], m[10], atol=1e-12)


def _dva_dnya(x2):
    """Бары: день 1 [1, 3, 2] (уровни дня 2: S1 = 1, R1 = 3, R2 = 4, R3 = 5), день 2 — x2."""
    den = pd.DatetimeIndex(["2021-03-01"] * 3 + ["2021-03-02"] * len(x2))
    return pd.DataFrame({"den": den}), np.array([1, 3, 2] + list(x2), float)


def prov_sobytie(RSm):
    iur = SG.IUR
    # День 2: x = [2,5, 3, 3,5, 4, 2, 3,5], уровень R1 = 3. Бар 3: 2,5 — ниже, нет. Бар 4: x = 3 = X: пробоя нет (X < x строго).
    # Бар 5: x[t−1] = 3 ≤ X (равенство допустимо) и 3,5 > 3 → событие, сила 0,5. Бар 6: x[t−1] = 3,5 > X → нет (уже выше).
    # Бар 7: падение, нет. Бар 8: x[t−1] = 2 ≤ 3 < 3,5 → событие, сила 0,5. Первый день событий нет.
    b, x = _dva_dnya([2.5, 3, 3.5, 4, 2, 3.5])
    napr, sila, i = RSm.sobytiya(b, {"urovni": ["R1"]}, x, iur)
    assert napr.tolist() == [0, 0, 0, 0, 0, 1, 0, 0, 1]
    np.testing.assert_allclose(sila, [0, 0, 0, 0, 0, 0.5, 0, 0, 0.5], atol=1e-12)
    assert i.tolist() == [-1] * 5 + [3, -1, -1, 3]
    # Несколько уровней на баре: x прыгает с 2 на 5,5 → R1 (сила 2,5), R2 (1,5), R3 (0,5) пробиты; берётся наибольшая сила — R1 (i = 3).
    b, x = _dva_dnya([2.0, 5.5, 2.0])
    n, s, i = RSm.sobytiya(b, {"urovni": ["R1", "R2", "R3"]}, x, iur)
    assert n.tolist() == [0, 0, 0, 0, 1, 0] and s[4] == pytest.approx(2.5) and i[4] == iur["R1"]
    n, s, i = RSm.sobytiya(b, {"urovni": ["R3", "R2"]}, x, iur)  # без R1: наибольшая сила — R2 (1,5), не порядок перечисления
    assert s[4] == pytest.approx(1.5) and i[4] == iur["R2"]


def prov_cena_i_ryad_rashodyatsya(RSm):
    # P1: цена пробивает R1 цены (102) на баре 9 (101 → 105), ряд — нет (x_A = ln 100 на баре 9, R1 ряда = ln 102,014). P2: цены нет, ряд пробивает на баре 8.
    r1, r2 = mk_rynok(P1), mk_rynok(P2)
    op_cena = V.normalizovat(BAZA)
    assert SG.sobytiya(r1["bary"]["A"], op_cena)["napr"].tolist() == [0] * 9 + [1, 0, 0]
    assert SG.sobytiya(r2["bary"]["A"], op_cena)["napr"].sum() == 0
    assert sobytiya_rynka(RSm, r1, "A")[0].sum() == 0
    assert sobytiya_rynka(RSm, r2, "A")[0].tolist() == [0] * 8 + [1, 0, 0, 0]


def _isportit(zakr, k, f):
    return {t: list(c[:k]) + [v * f[(i + j) % len(f)] for j, v in enumerate(c[k:])] for i, (t, c) in enumerate(zakr.items())}


def prov_zaglyadyvanie(RSm):
    # Порча закрытий всех бумаг с момента k и позже (×0,5; ×2; чередование) не меняет ряд и события на барах до k (и при sdvig 0, и при sdvig 1).
    for sd in (0, 1):
        chist = mk_rynok(P2)
        x0 = RSm.ryady(chist, sd)
        s0 = {t: sobytiya_rynka(RSm, chist, t, sdvig=sd) for t in P2}
        assert s0["A"][0].sum() == 1  # на чистой ленте событие есть (иначе проверка пуста)
        for k in range(1, 12):
            for f in ((0.5,), (2.0,), (0.6, 1.7)):
                r = mk_rynok(_isportit(P2, k, f))
                x = RSm.ryady(r, sd)
                for t in P2:
                    np.testing.assert_allclose(x[t][:k], x0[t][:k], atol=1e-12, err_msg=f"{t} k={k} sdvig={sd}")
                    np.testing.assert_array_equal(sobytiya_rynka(RSm, r, t, sdvig=sd)[0][:k], s0[t][0][:k], err_msg=f"{t} k={k}")


def prov_kesh(RSm):
    # Подмена закрытия одной бумаги на месте (тот же объект, та же длина) — другой ряд, не устаревший кэш; возврат значения — прежний ряд.
    r = mini({"A": [100, 110, 121, 121], "B": [50, 50, 55, 55], "C": [10, 11, 11, 12.1]})
    x0 = {t: v.copy() for t, v in RSm.ryady(r, 0).items()}
    staroe = r["bary"]["C"]["close"].to_numpy().copy()
    r["bary"]["C"]["close"] = np.array([10, 11, 13, 12.1])
    x1 = RSm.ryady(r, 0)
    assert not np.allclose(x1["A"], x0["A"]) and not np.allclose(x1["B"], x0["B"])
    r["bary"]["C"]["close"] = staroe
    for t in x0:
        np.testing.assert_allclose(RSm.ryady(r, 0)[t], x0[t], atol=1e-15)


PROVERKI = {"izvestnyj_ryad": prov_izvestnyj_ryad, "sdvig": prov_sdvig, "bumaga_ne_v_svoem_indekse": prov_bumaga_ne_v_svoem_indekse,
            "propusk_bara": prov_propusk_bara, "pervoe_izmenenie": prov_pervoe_izmenenie, "noch": prov_noch, "urovni_proshlogo_dnya": prov_urovni_proshlogo_dnya, "sobytie": prov_sobytie,
            "cena_i_ryad_rashodyatsya": prov_cena_i_ryad_rashodyatsya, "zaglyadyvanie": prov_zaglyadyvanie, "kesh": prov_kesh}


@pytest.mark.parametrize("imya", sorted(PROVERKI))
def test_povedenie_ryada(imya):
    PROVERKI[imya](RS)


# ---------- описание варианта ----------

def prov_hash_null(Var):
    """null = нет поля: канон без ключа, хэш прежний (синтетика и все описания карточек `kartochki/*_varianty.json`)."""
    opisaniya = [BAZA, {**BAZA, "filtr_obem": 2.0, "urovni": ["R1", "R2"]}, {"strategiya": "S6"}, {"strategiya": "S5"}]
    for f in sorted(glob.glob(str(KARTOCHKI / "*_varianty.json"))):
        vs = json.loads(Path(f).read_text(encoding="utf-8"))["varianty"]
        opisaniya += [v["opisanie"] for v in vs] if isinstance(vs, list) else []  # K*: словарь иного вида — не варианты кругов этапа
    assert len(opisaniya) > 20
    for op in opisaniya:
        s_null = {**op, "ryad_signala": None}
        assert "ryad_signala" not in Var.normalizovat(s_null)
        assert Var.normalizovat(s_null) == Var.normalizovat(op)
        assert Var.hash_opisaniya(s_null) == Var.hash_opisaniya(op)
        if "ryad_signala" not in json.dumps(op):  # у карточки C33 поле есть в заменах участников — там оно законно
            assert "ryad_signala" not in json.dumps(Var.normalizovat(s_null))


def test_hash_null():
    prov_hash_null(V)


def test_pole_zadano_kanon_i_hash():
    k = V.normalizovat({**BAZA, "ryad_signala": R0})
    assert k["ryad_signala"] == R0 and type(k["ryad_signala"]["sdvig"]) is int
    k1 = V.normalizovat({**BAZA, "ryad_signala": {"indeks": "ostalnye16", "sdvig": 1.0}})  # 1.0 → 1
    assert k1["ryad_signala"] == R1 and type(k1["ryad_signala"]["sdvig"]) is int
    assert V.normalizovat(k) == k  # идемпотентность
    hs = {V.hash_opisaniya(BAZA), V.hash_opisaniya({**BAZA, "ryad_signala": R0}), V.hash_opisaniya({**BAZA, "ryad_signala": R1})}
    assert len(hs) == 3


S6_ = {"strategiya": "S6", "tf": "M10", "ryad_signala": R0}
VYBOR = {"kandidaty": [{"filtr_obem": 1.0}, {"filtr_obem": 2.0}], "po": "vse", "okno_dnej": 60, "shag": "mesyac", "kriterij": "sharp"}
OTKAZY = {
    "lishnij_klyuch": {**BAZA, "ryad_signala": {**R0, "x": 1}},
    "net_sdvig": {**BAZA, "ryad_signala": {"indeks": "ostalnye16"}},
    "net_indeks": {**BAZA, "ryad_signala": {"sdvig": 0}},
    "indeks_imoex": {**BAZA, "ryad_signala": {"indeks": "imoex", "sdvig": 0}},
    "sdvig_2": {**BAZA, "ryad_signala": {"indeks": "ostalnye16", "sdvig": 2}},
    "sdvig_minus_1": {**BAZA, "ryad_signala": {"indeks": "ostalnye16", "sdvig": -1}},
    "sdvig_true": {**BAZA, "ryad_signala": {"indeks": "ostalnye16", "sdvig": True}},
    "sdvig_false": {**BAZA, "ryad_signala": {"indeks": "ostalnye16", "sdvig": False}},
    "sdvig_stroka": {**BAZA, "ryad_signala": {"indeks": "ostalnye16", "sdvig": "1"}},
    "sdvig_drob": {**BAZA, "ryad_signala": {"indeks": "ostalnye16", "sdvig": 0.5}},
    "ne_slovar": {**BAZA, "ryad_signala": "ostalnye16"},
    "ne_slovar_spisok": {**BAZA, "ryad_signala": [0]},
    "s6": S6_,
    "rezhim_otskok": {**BAZA, "rezhim": "otskok", "ryad_signala": R0},
    "storony_obe": {**BAZA, "storony": "obe", "ryad_signala": R0},
    "bez_podtverzhdeniya": {**BAZA, "podtverzhdenie": False, "ryad_signala": R0},
    "urovni_vid_fibo": {**BAZA, "urovni_vid": "fibo", "ryad_signala": R0},
    "urovni_period_ned": {**BAZA, "urovni_period": "ned", "ryad_signala": R0},
    "urovni_period_mes": {**BAZA, "urovni_period": "mes", "ryad_signala": R0},
    "vo_vtorom": {**BAZA, "vtoroe": {"opisanie": {"ryad_signala": R0}, "ves_pervogo": 1.0}},
    "v_kandidate_vybora": {**BAZA, "ryad_signala": R0, "vybor": {**VYBOR, "kandidaty": [{"ryad_signala": R0}, {"filtr_obem": 2.0}]}},
    "v_zamene_portfelya_neverno": {**BAZA, "portfel": [{"ryad_signala": {"indeks": "ostalnye16", "sdvig": 2}}, {}]},
}


@pytest.mark.parametrize("imya", sorted(OTKAZY))
def test_nevernoe_znachenie_otklonyaetsya(imya):
    with pytest.raises(V.OtkazVarianta, match="ryad_signala"):
        V.normalizovat(OTKAZY[imya])


def test_kontrol_dopustimye_opisaniya_prinimayutsya():
    # без этого отказы выше могли бы быть по другой причине: те же описания без ошибки в поле принимаются
    for sd in (0, 1):
        V.normalizovat({**BAZA, "ryad_signala": {"indeks": "ostalnye16", "sdvig": sd}})
    V.normalizovat({**BAZA, "tf": "H1", "ryad_signala": R0})
    V.normalizovat({**BAZA, "filtr_obem": 1.5, "stop_pct": 2.0, "sila_po": "obem", "urovni": ["S3", "R1", "R3"], "ryad_signala": R1})
    V.normalizovat({**BAZA, "vybor": VYBOR})
    V.normalizovat({**BAZA, "vtoroe": {"opisanie": {"storony": "long"}, "ves_pervogo": 1.0}})
    for imya in ("vo_vtorom", "v_kandidate_vybora", "v_zamene_portfelya_neverno"):
        assert OTKAZY[imya]  # описания существуют; отказ идёт именно по полю (match выше)
    V.normalizovat({**BAZA, "portfel": [{"ryad_signala": R0}, {}]})
    V.normalizovat({**BAZA, "ryad_signala": R0, "portfel": [{}, {"filtr_obem": 2.0}]})


def test_varianty_kartochki_c33_normalizuyutsya():
    # Карточка C33 (только чтение): 3301…3305 нормализуются; участников 20, 10, 10, 20, 10; поле в замене — у 10, 10, 10, 10 и ни у кого (3305).
    vs = json.loads((KARTOCHKI / "C33_varianty.json").read_text(encoding="utf-8"))["varianty"]
    assert [v["nomer"] for v in vs] == [3301, 3302, 3303, 3304, 3305]
    uch, s_polem = [], []
    for v in vs:
        k = V.normalizovat(v["opisanie"])
        uch.append(len(PF.uchastniki(k)))
        s_polem.append(sum(u["ryad_signala"] is not None for u in PF.uchastniki(k) if "ryad_signala" in u))
    assert uch == [20, 10, 10, 20, 10] and s_polem == [10, 10, 10, 10, 0]


def test_portfel_20_uchastnikov_s_polem():
    op = V.normalizovat({**BAZA, "portfel": [{"ryad_signala": R0, "filtr_obem": 0.5 + 0.1 * i} for i in range(20)]})
    uch = PF.uchastniki(op)
    assert len(uch) == 20 and all(u["ryad_signala"] == R0 for u in uch)
    with pytest.raises(V.OtkazVarianta):  # 21 — по-прежнему отказ (K_MAX = 20)
        V.normalizovat({**BAZA, "portfel": [{"ryad_signala": R0, "filtr_obem": 0.5 + 0.1 * i} for i in range(21)]})


# ---------- события: поведение через c_signaly ----------

def test_c_signaly_sobytiya_s_polem_otkazyvaet():
    r = mk_rynok(P2)
    with pytest.raises(ValueError, match="sobytiya_ryada"):
        SG.sobytiya(r["bary"]["A"], OP_R1)  # одной бумаге индекс не вычислить
    with pytest.raises(ValueError):
        SG.sobytiya_ryada(r["bary"]["A"], V.normalizovat(BAZA), np.zeros(12))  # ряд без поля в описании


def test_sobytiya_ryada_filtry_po_cene_bumagi():
    # Событие по ряду на баре 8 (P2). Окно входа [10:30, 17:00) снимает его (бар 10:20) — окно по времени бара; фильтр объёма — по объёму A.
    r = mk_rynok(P2, obem={"A": {8: 500.0}, "B": {8: 9000.0}, "C": {8: 9000.0}})
    A = r["bary"]["A"]
    x = RS.ryady(r, 0)["A"]
    assert SG.sobytiya_ryada(A, OP_R1, x)["napr"][8] == 1
    assert SG.sobytiya_ryada(A, V.normalizovat({**BAZA, "ryad_signala": R0, "okno_vhoda": ["10:30", "17:00"]}), x)["napr"][8] == 0
    s = SG.sobytiya_ryada(A, V.normalizovat({**BAZA, "ryad_signala": R0, "filtr_obem": 1.0}), x)  # объём A 500 < 1,0 · 1000
    assert s["napr"][8] == 0 and s["napr_syroj"][8] == 1  # сырое событие остаётся: фильтр действует только на вход
    r = mk_rynok(P2, obem={"A": {8: 2000.0}, "B": {8: 1.0}, "C": {8: 1.0}})
    s = SG.sobytiya_ryada(r["bary"]["A"], V.normalizovat({**BAZA, "ryad_signala": R0, "filtr_obem": 1.0}), RS.ryady(r, 0)["A"])
    assert s["napr"][8] == 1  # объём A достаточен, объём остальных значения не имеет
    assert s["i_urovnya"][8] == SG.IUR["R1"]


# ---------- русская фраза пакета ----------

def test_russkaya_fraza_paketa_est():
    for r, sd in ((R0, "на момент начала самого бара"), (R1, "на один шаг сетки времени раньше")):
        op = V.normalizovat({**BAZA, "urovni": ["R1", "R2"], "ryad_signala": r})
        TX.proverit_polya(op)  # поле известно тексту (иначе OtkazTeksta и пакет не соберётся)
        tekst = " ".join(TX._sobytie_s5(op))
        assert "по ряду x" in tekst and "индекс" in tekst and "R1, R2" in tekst and sd in tekst
    assert "по ряду x" not in " ".join(TX._sobytie_s5(V.normalizovat(BAZA)))
    assert {"ryad_signala", "ryad_signala.sdvig", "ryad_signala.indeks"} <= set(TX.NAZVANIYA)
