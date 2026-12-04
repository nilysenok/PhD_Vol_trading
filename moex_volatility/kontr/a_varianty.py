"""K4: подход A в двух вариантах окна отбора, снаружи `v4_c22a/` (файлы кода не правятся).

«как_напечатано» — `approach_a_v4` без изменений. «до_года_Y» — копия ТОЛЬКО этой функции, собранная из её же
исходника заменой двух строк: `_, train_end = ...` -> `train_end, _ = ...` (конец окна отбора = первый бар года Y,
а не первый бар года Y+1) и `train_mask[WARMUP:train_end]` -> `[WARMUP:train_end - 1]` (K5: доходность последнего бара
маски lr[t]=ln(c[t+1]/c[t]) берёт close первой сессии года Y; этот бар исключён). Дополнительно в копию вставлены две строки-зацепки (запись выбранных комбинаций); на
расчёт они не влияют (проверяется: позиции копии без замены равны позициям неизменной функции).
"""
import inspect
import json

import numpy as np
import pandas as pd

from . import dannye, pozicii_a

STROKA_OKNA = "        _, train_end = _year_bounds(dates, test_year)\n"
STROKA_OKNA_NOVAYA = "        train_end, _ = _year_bounds(dates, test_year)\n"
STROKA_MASKA = "        train_mask[WARMUP:train_end] = True\n"
STROKA_MASKA_NOVAYA = "        train_mask[WARMUP:train_end - 1] = True\n"   # K5: lr[train_end-1] берёт close[train_end] (год Y)
STROKA_REZERV = "        if not passing:\n"
STROKA_TOP10 = "        top10 = sorted(best_combos, key=lambda x: x[3], reverse=True)[:10]\n"
VARIANTY = ("kak_napechatano", "do_goda_Y")
ISTOCHNIK = ("пересчитано кодом c22a4b367, сетки: strategies_walkforward.py:78 (SIGNAL_GRIDS), "
             "strategies_walkforward_v4.py:301 (RM_GRIDS_V4), :282 (EXEC_GRID_DAILY)")


def _odin_raz(src, s):
    assert src.count(s) == 1, f"в исходнике approach_a_v4 строка найдена {src.count(s)} раз: {s!r}"


def sdelat_funkciyu(okno, sbor):
    """okno: 'do_goda' (конец окна — начало года Y) или 'vkl_god' (как в коде; мутант для теста).
    sbor — словарь, куда зацепки пишут выбор: sbor[год] = {...}. Возвращает approach_a_v4 с зацепками."""
    swf, v4 = pozicii_a.zagruzit_kod()
    src = inspect.getsource(v4.approach_a_v4)
    for s in (STROKA_OKNA, STROKA_MASKA, STROKA_REZERV, STROKA_TOP10):
        _odin_raz(src, s)
    if okno == "do_goda":
        src = src.replace(STROKA_OKNA, STROKA_OKNA_NOVAYA).replace(STROKA_MASKA, STROKA_MASKA_NOVAYA)
    else:
        assert okno == "vkl_god"
    src = src.replace(STROKA_REZERV, "        _ZAHVAT_REZERV(not passing)\n" + STROKA_REZERV)
    src = src.replace(STROKA_TOP10, STROKA_TOP10 + "        _ZAHVAT_TOP10(test_year, train_end, locals())\n")
    ns = dict(v4.__dict__)
    tek = {}

    def rezerv(flag):
        tek["rezerv"] = flag

    def top10(god, train_end, loc):
        dates = loc["dates"]
        rows = []
        for r, (sp, rm, ep, sh) in enumerate(loc["top10"], 1):
            key = (tuple(sorted(sp.items())), str(sorted(rm.items())))
            pe = v4.execution_layer(loc["cached_raw_pos"][key], loc["cached_strength"][key[0]],
                                    ep["consec_entry"], ep["min_hold"], ep["cooldown_bars"], ep["min_strength"])
            rows.append({"rang": r, "sp": dict(sp), "rm": dict(rm), "ep": dict(ep), "sharpe_okno": float(sh),
                         "ekspoziciya_okno_pct": float(v4.compute_exposure(pe, loc["train_mask"]))})
        sbor[god] = {"rezerv": tek["rezerv"], "okno_nachalo": pd.Timestamp(dates[v4.WARMUP]),
                     "okno_konec": pd.Timestamp(dates[train_end - 1]), "kombinacii": rows}

    ns.update(_ZAHVAT_REZERV=rezerv, _ZAHVAT_TOP10=top10)
    exec(compile(src, "<approach_a_v4:" + okno + ">", "exec"), ns)
    return ns["approach_a_v4"]


def _massivy(ticker, ceny):
    swf, v4 = pozicii_a.zagruzit_kod()
    t = ceny[ceny["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    a = {k: t[k].values.astype(np.float64) for k in ("close", "high", "low", "open", "volume")}
    a["dates"] = pd.to_datetime(t["date"].values)
    close = a["close"]
    lr = np.zeros(len(close))
    lr[:-1] = np.log(close[1:] / np.maximum(close[:-1], 1e-12))
    a["lr"] = lr
    a["ind"] = swf.compute_base(close, a["high"], a["low"], a["open"], a["volume"], False)
    a["sma"] = swf.precompute_sma_cache(
        close, sorted(set(swf.SIGNAL_GRIDS["S1"]["ma_window"] + swf.SIGNAL_GRIDS["S2"]["bb_window"])))
    return a


def _vyzvat(fn, sid, a):
    return fn(sid, "daily", a["close"], a["high"], a["low"], a["volume"], a["open"], a["ind"], a["sma"],
              {}, {}, {}, {}, None, a["dates"], False, a["lr"])


def _stroki_pozicii(res, a, ticker, sname, zagruzki=None):
    swf, _ = pozicii_a.zagruzit_kod()
    rows = []
    for year in dannye.GODA:
        pos = res.get(year)
        if pos is None:
            continue
        ys, ye = swf._year_bounds(a["dates"], year)[0], swf._year_bounds(a["dates"], year + 1)[0]
        for bar in range(ys, ye):
            rows.append((a["dates"][bar], ticker, sname, year, round(float(pos[bar]), 6),
                         round(float(pos[bar] * a["lr"][bar]), 8)))
    return pd.DataFrame(rows, columns=["date", "ticker", "strategy", "year", "position", "daily_gross_return"])


def sobrat_iz_kombinacij(sid, a, kombinacii_goda, test_end):
    """Позиции года из записанных комбинаций (через JSON-копию значений): тест на сохранность записи."""
    swf, v4 = pozicii_a.zagruzit_kod()
    st = []
    for k in kombinacii_goda:
        sp, rm, ep = (json.loads(json.dumps(k[x])) for x in ("sp", "rm", "ep"))
        sig, ex = v4.dispatch_signals(sid, a["close"], a["high"], a["low"], a["volume"], a["ind"], a["sma"],
                                      {}, {}, {}, {}, None, sp)
        strength = v4.dispatch_strength(sid, a["close"], a["ind"], a["sma"], {}, {}, {}, {}, sp)
        raw, _ = v4.dispatch_bt_atr_v3(sid, sig, ex, a["close"], a["high"], a["low"], a["ind"], rm,
                                       v4.WARMUP, test_end, 1)
        st.append(v4.execution_layer(raw, strength, ep["consec_entry"], ep["min_hold"],
                                     ep["cooldown_bars"], ep["min_strength"]))
    st = np.array(st)
    mag = np.mean(np.abs(st), axis=0)
    return np.where(mag > 0.5, 1.0, 0.0) * np.sign(np.sum(st, axis=0))


def bumaga(ticker, ceny, proverka=True):
    """Все варианты по одной бумаге. Возвращает (pozicii: {вариант: DataFrame}, parametry: список строк, kontrol: dict)."""
    swf, v4 = pozicii_a.zagruzit_kod()
    a = _massivy(ticker, ceny)
    poz, par, kontrol = {}, [], {}
    poz["kak_napechatano"] = pozicii_a.pozicii_bumagi(ticker, ceny)   # неизменная функция
    for var, okno in (("kak_napechatano", "vkl_god"), ("do_goda_Y", "do_goda")):
        for sid, sname in pozicii_a.STRATEGII:
            sbor = {}
            res, _, _, _ = _vyzvat(sdelat_funkciyu(okno, sbor), sid, a)
            df = _stroki_pozicii(res, a, ticker, sname)
            if var == "kak_napechatano":
                ref = poz[var][poz[var].strategy == sname].reset_index(drop=True)
                kontrol[(var, sname, ticker, "kopiya=neizmenennaya")] = bool(df.reset_index(drop=True).equals(ref))
            else:
                poz.setdefault(var, []).append(df)
            _parametry(par, var, sname, ticker, sbor, sid, a, res, kontrol, proverka)
    poz["do_goda_Y"] = pd.concat(poz["do_goda_Y"], ignore_index=True)
    return poz, par, kontrol


def _parametry(par, var, sname, ticker, sbor, sid, a, res, kontrol, proverka):
    swf, _ = pozicii_a.zagruzit_kod()
    for year, z in sorted(sbor.items()):
        if year not in dannye.GODA:
            continue
        if proverka:
            te = swf._year_bounds(a["dates"], year + 1)[1] if year < 2026 else len(a["close"])
            pos = sobrat_iz_kombinacij(sid, a, z["kombinacii"], te)
            ys, ye = swf._year_bounds(a["dates"], year)[0], swf._year_bounds(a["dates"], year + 1)[0]
            kontrol[(var, sname, ticker, year)] = bool(np.array_equal(pos[ys:ye], res[year][ys:ye]))
        for k in z["kombinacii"]:
            par.append({"strategiya": sname, "bumaga": ticker, "god": year, "variant": var, "rang": k["rang"],
                        "parametry": " | ".join(f"{g}: " + ", ".join(f"{n}={v}" for n, v in k[x].items())
                                                for g, x in (("signal", "sp"), ("risk", "rm"), ("ispolnenie", "ep"))),
                        "signal_json": json.dumps(k["sp"]), "risk_json": json.dumps(k["rm"]),
                        "ispolnenie_json": json.dumps(k["ep"]),
                        "sharpe_okno": k["sharpe_okno"], "ekspoziciya_okno_pct": k["ekspoziciya_okno_pct"],
                        "okno_nachalo": z["okno_nachalo"].date().isoformat(),
                        "okno_konec": z["okno_konec"].date().isoformat(),
                        "rezerv_sorabotal": bool(z["rezerv"]), "istochnik": ISTOCHNIK})
