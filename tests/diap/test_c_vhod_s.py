"""Ц7б: поле `vhod_s` — отложенный вход (круг 9; правило — docs/plany/diap/krugi/c9_razbor_S6.md, раздел 3.1; контракт — C_KONTRAKT_DOP2.md).

Решение о входе — на закрытии бара t как прежде (событие, фильтры, место `top_n` занято с бара t); позиция 0 на барах дня с началом
раньше `vhod_s`; вход по открытию первого бара дня с началом ≥ `vhod_s` (нет такого бара — по открытию следующего бара бумаги); бар t+1 уже
не раньше `vhod_s` — обычный вход на t+1. Настоящие модули Ц2, данные — синтетика (M10). Каталог модулей подменяется C_DIAP_SKRIPTY.
Мутации (таблица — C7b_OTCHET.md): вход на t+1 вопреки `vhod_s`; место `top_n` занимается только с бара входа; цена входа — открытие бара t+1;
решение по бару 18:00 (заглядывание); `vhod_s` пробрасывается во второе правило; `<=` вместо `<` у границы `vhod_s`; день входа вместо дня события.
"""
import os
import sys
from math import log
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_dvizhok as D  # noqa: E402
import c_ispolnenie as E  # noqa: E402
import c_otbor as O  # noqa: E402
import c_signaly as S  # noqa: E402
import c_variant as V  # noqa: E402
import test_c_c4 as C4  # noqa: E402  (кадры, рынок, события, порча баров — общие помощники)

KOM = 0.0005
D1, D2 = "2021-03-01", "2021-03-02"
OP = {"strategiya": "S6", "tf": "M10", "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:10", "vyhod_uroven": False, "vhod_s": "18:00"}
I12, I13, I18 = 12, 13, 48  # индексы баров 12:00, 13:00 и 18:00 дня D1 (10:00 — индекс 0, шаг 10 минут, 54 бара 10:00…18:50)


@pytest.fixture(autouse=True)
def _svoi_moduli(monkeypatch):
    for imya, m in (("c_variant", V), ("c_signaly", S), ("c_ispolnenie", E), ("c_dvizhok", D), ("c_otbor", O)):
        monkeypatch.setitem(sys.modules, imya, m)


def vremya():
    """D1 10:00…18:50 (индексы 0…53) и D2 10:00…11:00 (54…60)."""
    return list(pd.date_range(f"{D1} 10:00", f"{D1} 18:50", freq="10min")) + list(pd.date_range(f"{D2} 10:00", f"{D2} 11:00", freq="10min"))


def ceny(c=None):
    """Закрытия по умолчанию — медленный рост; открытие бара = закрытие предыдущего (разрывов нет)."""
    c = 100.0 * np.exp(0.001 * np.arange(len(vremya()))) if c is None else np.asarray(c, float)
    return np.r_[c[0], c[:-1]], c


def lenta(c=None, vr=None, **extra):
    o, c = ceny(c)
    return C4.kadry(vremya() if vr is None else vr, o, c, **extra)


def rynok(dfs):
    r = C4.rynok_iz(dfs)
    r["tf"] = "M10"
    return r


def poz_sobytiya(dfs, spec, op=None):
    """Позиции ядра по готовым событиям: spec — {бумага: {индекс бара: (знак, сила)}}."""
    r = rynok(dfs)
    poz, sd = E.pozicii(r, dict(OP, **(op or {})), {tk: C4.ev(len(d), spec.get(tk)) for tk, d in dfs.items()})
    return r, poz, sd


def net_ruchnoj(o, c, poz, kom=KOM):
    """Σ prev·ln(open/close_prev) + poz·ln(close/open) − комиссия·|Δpoz| по барам (раздел 3 контракта), независимо от кода."""
    t = 0.0
    prev = 0.0
    for i in range(len(poz)):
        if i and prev:
            t += prev * log(o[i] / c[i - 1])
        t += poz[i] * log(c[i] / o[i]) - kom * abs(poz[i] - prev)
        prev = poz[i]
    return t


# ---------- известный ответ ----------

def test_sobytie_12_00_poziciya_nol_do_17_50_edinica_s_18_00_vyhod_D1_10_10():
    _, poz, sd = poz_sobytiya({"A": lenta()}, {"A": {I12: (1, 1.0)}})
    ozhid = np.zeros(61)
    ozhid[I18:55] = 1.0                                   # с открытия 18:00 дня D до открытия 10:10 дня D+1 (бар 10:00 дня D+1 — индекс 54)
    np.testing.assert_array_equal(poz["A"], ozhid)
    assert poz["A"][17] == 0 and poz["A"][47] == 0       # 17:50 — позиции ещё нет
    s = sd.iloc[0]
    assert len(sd) == 1 and s["vhod"] == pd.Timestamp(f"{D1} 18:00") and s["vyhod"] == pd.Timestamp(f"{D2} 10:10")
    assert s["prichina"] == "vremya" and s["barov"] == 7


def test_komissiya_cena_vhoda_i_net_na_bare_18_00():
    dfs = {"A": lenta()}
    r, poz, sd = poz_sobytiya(dfs, {"A": {I12: (1, 1.0)}})
    b = r["bary"]["A"]
    d = E.v_dni(b, poz["A"])
    assert list(d["komissiya"]) == [pytest.approx(KOM)] * 2 and list(d["vhody"]) == [1, 0]     # вход — в день события (бар 18:00), выход — в D+1
    assert d["oborot"].iloc[0] == pytest.approx(1.0)                                          # комиссия не на баре 12:10
    assert sd["cena_vhoda"].iloc[0] == pytest.approx(b["open"].iloc[I18]) and sd["cena_vhoda"].iloc[0] != pytest.approx(b["open"].iloc[I13])
    assert d["net"].sum() == pytest.approx(net_ruchnoj(b["open"].to_numpy(), b["close"].to_numpy(), poz["A"]), abs=1e-12)
    assert sd["rezultat"].iloc[0] == pytest.approx(d["net"].sum(), abs=1e-12)


def test_bez_vhod_s_vhod_na_sleduyushchem_bare_kontrol():
    """Контроль: те же события без поля — вход на баре t+1 (12:10); значит тест выше действительно различает правила."""
    _, poz, sd = poz_sobytiya({"A": lenta()}, {"A": {I12: (1, 1.0)}}, {"vhod_s": None})
    assert poz["A"][I12] == 0 and poz["A"][I13] == 1 and sd["vhod"].iloc[0] == pd.Timestamp(f"{D1} 12:10")


@pytest.mark.parametrize("ibar, pervyj", [(46, 48), (47, 48), (48, 49), (49, 50)])
def test_bar_t_plus_1_uzhe_ne_ranshe_vhod_s_vhod_obychnyj(ibar, pervyj):
    """17:40 → t+1 = 17:50 < 18:00, ждём 18:00; 17:50 → t+1 = 18:00 (ровно vhod_s) — обычный вход; 18:00, 18:10 — обычный вход на t+1."""
    _, poz, _ = poz_sobytiya({"A": lenta()}, {"A": {ibar: (1, 1.0)}})
    assert list(np.flatnonzero(poz["A"])[:1]) == [pervyj]


def test_top_n_1_mesto_zanyato_s_bara_resheniya_B_ne_vhodit():
    dfs = {"A": lenta(), "B": lenta()}
    _, poz, sd = poz_sobytiya(dfs, {"A": {I12: (1, 1.0)}, "B": {I13: (1, 1.0)}}, {"top_n": 1})
    assert not poz["B"].any() and poz["A"][I18] == 1 and list(sd["ticker"]) == ["A"]
    _, poz2, sd2 = poz_sobytiya(dfs, {"A": {I13: (1, 1.0)}, "B": {I12: (1, 1.0)}}, {"top_n": 1})    # порядок событий обратный — выигрывает B
    assert not poz2["A"].any() and poz2["B"][I18] == 1 and list(sd2["ticker"]) == ["B"]


def test_top_n_2_vtoraya_bumaga_vhodit_v_18_00_vmeste_s_pervoj():
    dfs = {"A": lenta(), "B": lenta()}
    _, poz, _ = poz_sobytiya(dfs, {"A": {I12: (1, 1.0)}, "B": {I13: (1, 1.0)}}, {"top_n": 2})
    assert poz["A"][I18] == 1 and poz["B"][I18] == 1 and not poz["A"][:I18].any() and not poz["B"][:I18].any()


def test_net_bara_vhoda_nulevoj_komissii_do_18_00_net():
    r, poz, _ = poz_sobytiya({"A": lenta()}, {"A": {I12: (1, 1.0)}})
    b = r["bary"]["A"]
    g, dp, _ = E._net_bar(b["open"].to_numpy(), b["close"].to_numpy(), poz["A"], KOM)
    assert dp[:I18].sum() == 0 and dp[I18] == 1.0 and g[:I18].sum() == 0


def test_stop_po_cene_otkrytiya_bara_vhoda_a_ne_bara_resheniya():
    """Цена входа для стопа — открытие бара 18:00 (110), а не 12:10 (100): стоп 1·ATR(2) = 108, закрытие 18:00 — 107 → выход по стопу."""
    c = np.full(61, 100.0)
    c[47:] = 110.0
    c[I18] = 107.0
    _, poz, sd = poz_sobytiya({"A": lenta(c)}, {"A": {I12: (1, 1.0)}}, {"stop_atr": 1.0})
    assert poz["A"][I18] == 1 and poz["A"][I18 + 1] == 0 and sd["prichina"].iloc[0] == "stop"
    assert sd["cena_vhoda"].iloc[0] == 110.0 and sd["barov"].iloc[0] == 1


def test_net_stopa_i_celi_schitayutsya_ot_ceny_vhoda_cel():
    """Цель 1·ATR: от 110 это 112; закрытие 18:00 — 113 → цель; от 100 (бар решения) цель 102 сработала бы так же, но стоп — нет (контроль выше)."""
    c = np.full(61, 100.0)
    c[47:] = 110.0
    c[I18] = 113.0
    _, poz, sd = poz_sobytiya({"A": lenta(c)}, {"A": {I12: (1, 1.0)}}, {"cel_atr": 1.0})
    assert sd["prichina"].iloc[0] == "cel" and sd["barov"].iloc[0] == 1


def test_net_bara_s_vhod_s_v_den_sobytiya_vhod_na_sleduyushchem_bare_bumagi():
    """День события кончается в 16:50 — бара ≥ 18:00 нет: вход по открытию следующего бара бумаги (10:00 дня D+1);
    `derzhat_dnej` — от дня события D, поэтому выход уже на 10:10 дня D+1, а не днём позже."""
    vr = list(pd.date_range(f"{D1} 10:00", f"{D1} 16:50", freq="10min")) + list(pd.date_range(f"{D2} 10:00", f"{D2} 11:00", freq="10min"))
    r, poz, sd = poz_sobytiya({"A": lenta(np.linspace(100, 101, len(vr)), vr)}, {"A": {I12: (1, 1.0)}})
    ozhid = np.zeros(len(vr))
    ozhid[42] = 1.0                                       # индекс 42 — 10:00 дня D+1
    np.testing.assert_array_equal(poz["A"], ozhid)
    s = sd.iloc[0]
    assert s["vhod"] == pd.Timestamp(f"{D2} 10:00") and s["vyhod"] == pd.Timestamp(f"{D2} 10:10") and s["barov"] == 1


def test_bar_rovno_vhod_s_vhodit_granica_nestrogaya():
    """Событие 17:00 (индекс 42), vhod_s = 17:50: первый бар с началом ≥ vhod_s — сам 17:50 (индекс 47), а не 18:00."""
    _, poz, _ = poz_sobytiya({"A": lenta()}, {"A": {42: (1, 1.0)}}, {"vhod_s": "17:50"})
    assert list(np.flatnonzero(poz["A"])[:1]) == [47]


# ---------- время: порча баров после T не меняет позиций до T (в том числе T между событием и входом) ----------

@pytest.mark.parametrize("ot", [I13, 30, 47, I18])
def test_porcha_barov_ne_menyaet_pozicii_do_T_T_mezhdu_sobytiem_i_vhodom(ot):
    """T = ot: событие 12:00, вход 18:00. Решение по бару 18:00 (мутация) ловится только при T = 18:00: закрытие бара 18:00 ниже открытия."""
    c = 100.0 * np.exp(0.001 * np.arange(61))
    a = poz_sobytiya({"A": lenta(c)}, {"A": {I12: (1, 1.0)}})[1]["A"]
    o2 = np.r_[c[0], c[:-1]]
    c2 = c.copy()
    c2[ot:] *= 0.9
    o2[ot:] *= 0.95
    b = poz_sobytiya({"A": C4.kadry(vremya(), o2, c2)}, {"A": {I12: (1, 1.0)}})[1]["A"]
    np.testing.assert_array_equal(a[:ot + 1], b[:ot + 1])
    assert a[I18] == 1


# ---------- полный счёт: события S6 по настоящим сигналам, второе правило ----------

PUT = [100.0] * 12 + [102.0] * 8 + [97.0] * 41     # пробой вверх на баре 12:00 (индекс 12), ниже VWAP на 1·ATR с бара 20 (13:20)


def _s6(**kw):
    op = {"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "otkl_atr": 0.5, "storony": "long", "perenos": True, "derzhat_dnej": 1,
          "vremya_vyhoda": "10:10", "vyhod_uroven": False, "okno_vhoda": ["11:00", "17:00"], "vhod_s": "18:00"}
    op.update(kw)
    return op


def _schet(op, c=PUT):
    r = C4.rynok_iz({"A": lenta(c, vwap_den=100.0)})
    r["tf"] = "M10"
    return D.poschitat(r, op, s_poziciyami=True)


def test_poschitat_s_nastoyashchimi_sobytiyami_vhod_s_18_00():
    res = _schet(_s6())
    p = res["pozicii"]["poz"].to_numpy()
    assert not p[:I18].any() and (p[I18:55] == 1).all() and p[55] == 0
    s = res["sdelki"].iloc[0]
    assert len(res["sdelki"]) == 1 and s["vhod"] == pd.Timestamp(f"{D1} 18:00") and s["cena_vhoda"] == 97.0


def test_vtoroe_pravilo_ne_otkladyvaetsya_vhod_s_tolko_u_bazy():
    """База (пробой) ждёт 18:00, второе правило (отскок, событие 13:20) входит по обычному правилу на 13:30 и выходит в 18:00 по времени:
    итог — наибольшая из двух позиций, одна непрерывная позиция с 13:30 до 10:10 следующего дня."""
    op = _s6(vtoroe={"opisanie": {"rezhim": "otskok", "otkl_atr": 1.0, "storony": "long", "vyhod_uroven": False}, "ves_pervogo": 1.0})
    res = _schet(op)
    p = res["pozicii"]["poz"].to_numpy()
    assert not p[:21].any() and (p[21:55] == 1).all() and p[55] == 0
    assert len(res["sdelki"]) == 1 and res["sdelki"]["vhod"].iloc[0] == pd.Timestamp(f"{D1} 13:30")


# ---------- описание варианта ----------

def test_hash_bez_vhod_s_ne_izmenilsya_pole_v_kanon_tolko_kogda_zadano():
    assert V.hash_opisaniya({"strategiya": "S5"}) == "3347857da443983b"
    assert V.hash_opisaniya({"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long"}) == "7f3acd959e73b1e0"
    assert "vhod_s" not in V.normalizovat({"strategiya": "S6"}) and "vhod_s" not in V.normalizovat({"strategiya": "S6", "vhod_s": None})
    assert V.hash_opisaniya(dict(OP, vhod_s=None)) == V.hash_opisaniya({k: v for k, v in OP.items() if k != "vhod_s"})
    assert len({V.hash_opisaniya(OP), V.hash_opisaniya(dict(OP, vhod_s=None)), V.hash_opisaniya(dict(OP, vhod_s="17:00"))}) == 3
    k = V.normalizovat(OP)
    assert k["vhod_s"] == "18:00" and V.normalizovat(k) == k and V.hash_opisaniya(k) == V.hash_opisaniya(OP)


VTOROE = {"opisanie": {"rezhim": "otskok", "storony": "long"}, "ves_pervogo": 1.0}


@pytest.mark.parametrize("op", [
    {k: v for k, v in OP.items() if k != "perenos"},                                           # без переноса
    dict(OP, perenos=False),
    {k: v for k, v in OP.items() if k != "derzhat_dnej"},                                      # без derzhat_dnej
    dict(OP, derzhat_dnej=None),
    *[dict(OP, vhod_s=x) for x in ("6pm", "24:00", "18:60", "18", "18:0", 18, 18.0, True, ["18:00"])],
    dict(OP, storony="long", vtoroe={"opisanie": {"rezhim": "otskok", "storony": "long", "vhod_s": "18:00"}}),     # внутри vtoroe
    dict(OP, storony="long", vtoroe={"opisanie": {"rezhim": "otskok", "storony": "long", "perenos": True, "derzhat_dnej": 1,
                                                  "vhod_s": "18:00"}}),                                           # и когда сам по себе был бы допустим
    dict(OP, storony="long", vybor={"kandidaty": [{"otkl_atr": 0.3}, {"vhod_s": "17:00"}], "po": "vse", "okno_dnej": 60,
                                    "shag": "mesyac", "kriterij": "summa"}),                    # в замене кандидата vybor
])
def test_vhod_s_otkaz(op):
    with pytest.raises(V.OtkazVarianta):
        V.normalizovat(op)


def test_vhod_s_s_vtoroe_dopustim_u_bazy():
    k = V.normalizovat(dict(OP, storony="long", vtoroe=VTOROE))
    assert k["vhod_s"] == "18:00" and "vhod_s" not in k["vtoroe"]["opisanie"]


# ---------- случайные варианты ----------

def _sluchajnyj(rng, vhod_s):
    op = {"strategiya": "S6", "tf": "H1", "rezhim": str(rng.choice(["otskok", "proboj"])), "otkl_atr": float(rng.choice([0.2, 0.3, 0.5])),
          "perenos": True, "derzhat_dnej": int(rng.integers(1, 3)), "vyhod_uroven": bool(rng.integers(2)), "vhod_s": vhod_s,
          "razmer": float(rng.choice([0.25, 1.0]))}
    if rng.random() < 0.5:
        op["top_n"] = int(rng.integers(2, 5))
    if rng.random() < 0.5:
        op["maks_barov"] = int(rng.integers(2, 6))
    return op


@pytest.mark.parametrize("seed", range(8))
def test_sluchajnye_varianty_vhod_ne_ranshe_vhod_s_i_vhod_s_ranshe_dnya_ravno_prezhnemu(seed):
    rng = np.random.default_rng(700 + seed)
    r = C4._rynok_sluchajnyj(C4._dlinnaya(60 + seed, ndnej=100))
    op = _sluchajnyj(rng, "15:00")
    sd = D.poschitat(r, op)["sdelki"]
    assert len(sd) > 5, op
    minuty = sd["vhod"].dt.hour * 60 + sd["vhod"].dt.minute
    assert (minuty >= 15 * 60).all()                                       # в каждый день есть бар ≥ 15:00: входов раньше нет
    p_ran = D.poschitat(r, dict(op, vhod_s="10:00"), s_poziciyami=True)["pozicii"]["poz"].to_numpy()
    p_bez = D.poschitat(r, dict(op, vhod_s=None), s_poziciyami=True)["pozicii"]["poz"].to_numpy()
    np.testing.assert_array_equal(p_ran, p_bez)                            # vhod_s = 10:00 — ни один t+1 не раньше него: отложенных входов нет


@pytest.mark.parametrize("seed", range(10))
def test_t25_porcha_budushchego_ne_menyaet_pozicii_do_T(seed):
    rng = np.random.default_rng(800 + seed)
    dl, op = C4._dlinnaya(900 + seed), _sluchajnyj(rng, ["13:00", "15:00", "17:00"][seed % 3])
    setka = pd.DatetimeIndex(np.unique(dl["vremya"]))
    T = setka[int(len(setka) * rng.uniform(0.4, 0.95))]
    a = D.poschitat(C4._rynok_sluchajnyj(dl), op, s_poziciyami=True)
    b = D.poschitat(C4._rynok_sluchajnyj(C4._isportit(dl, T, rng)), op, s_poziciyami=True)
    pa, pb = (r["pozicii"][r["pozicii"]["vremya"] <= T].reset_index(drop=True) for r in (a, b))
    assert pa.equals(pb) and (pa["poz"] != 0).any(), op
    da, db = (r["dni"][r["dni"]["den"] < T.normalize()].reset_index(drop=True) for r in (a, b))
    pd.testing.assert_frame_equal(da, db, check_exact=True)
