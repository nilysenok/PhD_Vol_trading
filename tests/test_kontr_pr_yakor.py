"""G3: якорь. Дневной базовый вариант (правила диссертации) при исполнении «закрытие t» = код диссертации и `chestnyj/portfel_e.py`.

Позиции движка (signaly + avtomat) = позиции `chestnyj/dvizhok.pozicija_odnoj` (тот же код v4_c22a) побитно; шесть показателей и корреляция S1–S2
= `portfel_e._iz_net` (допуск 1e-12) на тех же позициях. Режим якоря (`yakor=True`, `razmetka="stroka"`): стоп/цель по закрытию бара,
комиссия по |Δ позиции|, строка бара = переход t→t+1 (как в диссертации) — только здесь, в расчёте кругов не используется.
Те же сравнения на разработке — если есть `out/pravila/razrabotka/bars_1d.parquet` (первые 8 бумаг, комбинации сетки диссертации).
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr import a_varianty, metriki
from moex_volatility.kontr.chestnyj import dvizhok, portfel_e
from moex_volatility.kontr.chestnyj import tri_ispolneniya as isp
from moex_volatility.kontr.pravila import avtomat, pokazateli, pokazateli_schet as ps, signaly, variant

WARMUP = 200
PRAV = {
    "S1": {"vhod": {"okno": 20, "porog": 1.5},
           "dop": {"rezhim_vol_max": 1.2, "serija": {"n": 5, "k": 3}},
           "obem": {"min_obem": {"okno": 20, "doli": 0.5}, "max_obem": {"okno": 5, "doli": 1.0}},
           "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 15, "stop_atr": 1.5, "cel_atr": 3.0}},
    "S2": {"vhod": {"okno": 20, "porog": 1.5},
           "dop": {"rezhim_vol_max": 1.2, "serija": {"n": 5, "k": 3}},
           "obem": {"min_obem": {"okno": 20, "doli": 0.5}, "max_obem": {"okno": 5, "doli": 1.0}},
           "vyhod": {"srednyaya": {"tip": "peresechenie"}, "max_bar": 15, "stop_atr": 1.5, "cel_atr": 3.0}},
}
SP = {"S1": {"ma_window": 20, "z_entry": 1.5, "z_exit": 0.5}, "S2": {"bb_window": 20, "bb_std": 1.5}}
RM = {"sl_mult": 1.5, "tp_mult": 3.0, "max_hold": 15, "breakeven_trigger": None, "cooldown_bars": 0, "partial_exit": False}
EP = {"consec_entry": 1, "min_hold": 0, "cooldown_bars": 0, "min_strength": 0.0}


def _ceny(bary):
    fr = []
    for t, df in bary.items():
        d = df.rename(columns={"datetime": "date"}).assign(ticker=t)
        fr.append(d[["ticker", "date", "open", "high", "low", "close", "volume"]])
    return pd.concat(fr, ignore_index=True)


def _sravnenie(bary, bumagi, ist, per_start):
    """Возвращает (позиции движка, позиции диссертации, показатели движка, показатели portfel_e) по обеим стратегиям."""
    ceny = _ceny(bary)
    v = variant.iz_slovarya({"id": "yakor", "S1": PRAV["S1"], "S2": PRAV["S2"]})
    per = ps.Period(per_start, pd.Timestamp(bary[bumagi[0]]["datetime"].max()), None, 0)
    r = ps.schitat_variant(ist, v, per, S.stavka_const, es=(0,), bumagi=bumagi, yakor=True, razmetka="stroka", razgon=WARMUP)[0]
    pos_m, pos_d, port_d, met_d = {}, {}, {}, {}
    for sid in ("S1", "S2"):
        pr = getattr(v, sid)
        nets, qs = [], []
        pos_m[sid], pos_d[sid] = {}, {}
        for t in bumagi:
            nab = signaly.gotovit(ist, t, sid, pr)
            n = len(nab.c)
            x = avtomat.zapusk(nab, np.ones(n, dtype=bool), WARMUP, n, avtomat.parametry(pr, 0, metriki.KOMISSIYA, yakor=True))
            pos_m[sid][t] = x[0]
            a = a_varianty._massivy(t, ceny)
            p = dvizhok.pozicija_odnoj(sid, a, SP[sid], RM, EP)
            pos_d[sid][t] = p
            lr, lo, lc = a["lr"], *isp.ceny_otkrytie(a["open"], a["close"])
            nets.append(isp.chistaya(p[WARMUP:], 0, lr[WARMUP:], lo[WARMUP:], lc[WARMUP:], metriki.KOMISSIYA))
            qs.append(isp.v_pozicii(p[WARMUP:], 0))
        daty = pd.DatetimeIndex(bary[bumagi[0]]["datetime"].values[WARMUP:])
        rf, kr = S.stavka_const(daty)
        fake = SimpleNamespace(idx=[np.arange(len(daty))] * len(bumagi), daty=daty, rf=rf, kr=kr)
        met_d[sid], port_d[sid] = portfel_e._iz_net(fake, np.array(nets), np.array(qs))
    return pos_m, pos_d, r, met_d, port_d


def _proverit(bary, bumagi, ist):
    start = pd.Timestamp(bary[bumagi[0]]["datetime"].values[WARMUP])
    pos_m, pos_d, r, met_d, port_d = _sravnenie(bary, bumagi, ist, start)
    n_poz = 0
    for sid in ("S1", "S2"):
        for t in bumagi:
            assert np.array_equal(pos_m[sid][t], pos_d[sid][t]), (sid, t)
            n_poz += int(np.count_nonzero(pos_d[sid][t]))
        for k, x in zip(portfel_e.KLYUCHI, met_d[sid]):
            assert getattr(r.S1 if sid == "S1" else r.S2, "shest")[k] == pytest.approx(x, abs=1e-12, rel=1e-12), (sid, k)
    korr_d = metriki.korrelyaciya(port_d["S1"], port_d["S2"])
    assert r.korr == pytest.approx(korr_d, abs=1e-12)
    return n_poz


def test_yakor_sintetika():
    bumagi = variant.BUMAGI[:6]
    bary = S.bary_1d(1400, 5, bumagi=bumagi, sigma=0.02)
    ist = S.istochnik_iz({"1d": bary}, {"1d": S.indeks_1d(1400)})
    assert _proverit(bary, bumagi, ist) > 300      # позиции не пустые: сравнение содержательное


RAZR = Path(__file__).resolve().parents[1] / "moex_volatility" / "kontr" / "out" / "pravila" / "razrabotka" / "bars_1d.parquet"


@pytest.mark.skipif(not RAZR.exists(), reason="нет данных разработки K12")
def test_yakor_razrabotka():
    from moex_volatility.kontr.pravila import dannye_tf
    bary = dannye_tf.zagruzit("1d", "razrabotka")
    bumagi = variant.BUMAGI[:8]
    ist = S.istochnik_iz({"1d": bary}, {"1d": dannye_tf.zagruzit_indeks("1d", "razrabotka")})
    # якорь по общей части дат: выравниваем на даты первой бумаги (метрики сравниваются на одних и тех же строках)
    daty = set(bary[bumagi[0]]["datetime"])
    for t in bumagi:
        daty &= set(bary[t]["datetime"])
    bary = {t: bary[t][bary[t]["datetime"].isin(daty)].reset_index(drop=True) for t in bumagi}
    ist = S.istochnik_iz({"1d": bary}, {"1d": dannye_tf.zagruzit_indeks("1d", "razrabotka")})
    assert _proverit(bary, bumagi, ist) > 500


def test_dnevnoj_razmetka_stroka_i_realizaciya():
    """Известный ответ: позиция 1 на барах 1–2, доход бара t = ln(C[t]/C[t−1]); «stroka» сдвигает доход на бар назад."""
    t_ns = pd.date_range("2020-01-01", periods=4).values.astype("datetime64[ns]").astype(np.int64)
    pos = np.array([0.0, 1.0, 1.0, 0.0])
    gross = np.array([0.0, 0.0, 0.02, 0.01])      # бар 2 принёс 0.02, бар 3 — 0.01 (позиция 1 на конец бара 2)
    kom = np.array([0.0, 0.001, 0.0, 0.001])
    r = pokazateli.dnevnoj(t_ns, pos, gross, kom, 0, 4)
    assert np.allclose(r["net"], [0.0, -0.001, 0.02, 0.009])
    assert np.allclose(r["q"], [pokazateli.EPS_POZ * 0, 1.0, 1.0, pokazateli.EPS_POZ], atol=1e-11)   # бар 3: net != 0 при нулевой позиции
    s = pokazateli.dnevnoj(t_ns, pos, gross, kom, 0, 4, "stroka")
    assert np.allclose(s["net"], [0.0, 0.02 - 0.001, 0.01, -0.001])
    assert np.allclose(s["q"], [0.0, 1.0, 1.0, 0.0])
