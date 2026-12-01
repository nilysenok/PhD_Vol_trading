"""Р8c-VK1, G6: «попробуй сломать».

`--author NAME` — мутант NAME в памяти (`vk1_mutants.apply`), затем тесты автора `tests/test_gl3v_t4k1_*.py` в том же процессе; печать «пойман / не пойман».
`--own` — те же мутанты своим кодом на реальных рядах (М17 dev, h22 full для PIT) и на синтетике с известным ответом; чувствительность PIT по закону об АО.
`--all` — все мутанты автора последовательно (по одному дочернему процессу), затем `--own`; пишет `out/mut_author.csv`, `out/mut_own.csv`.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vk1_lib as V  # noqa: E402
import vk1_mutants as MU  # noqa: E402

OUT = HERE / "out"
TESTS = [f"tests/test_gl3v_t4k1_{n}.py" for n in ("events", "layer", "mut", "run", "reg", "rep")]


def author(name: str) -> int:
    sys.path.insert(0, str(V.ROOT))
    import pytest
    MU.apply(name)

    class Rec:
        def __init__(self):
            self.failed, self.passed = [], 0

        def pytest_runtest_logreport(self, report):
            if report.when == "call" or report.outcome == "failed":
                if report.failed:
                    self.failed.append(report.nodeid.split("::")[-1])
                elif report.when == "call" and report.passed:
                    self.passed += 1
    r = Rec()
    pytest.main([str(V.ROOT / t) for t in TESTS] + ["-q", "-p", "no:cacheprovider", "--no-header", "-rN"], plugins=[r])
    print(f"MUT {name}: упало {len(r.failed)}, прошло {r.passed}; упавшие: {r.failed}")
    return 0


def m17_k1(key, ev, cl, years, **kw) -> float:
    y = key["y"].to_numpy(float)
    g2 = V.g2_rows(key, ev, cl, **kw)
    return V.m17(key, V.qlike(y, np.exp(V.layer(key["lb0"].to_numpy(float), g2))), years), int((g2 > 0).sum())


def own() -> pd.DataFrame:
    import vk1_core as C
    rows = []
    es, ea = V.events(True), V.events(False)
    es_nounit = V.events(True, units=False)
    op = MU._opens()
    for scope, hs in (("dev", (1, 5, 22)), ("full", (1, 5, 22))):
        cal, cl = V.calendar(scope), V.closes(scope)
        yrs = C.DEV_Y if scope == "dev" else C.FULL_Y
        evs = V.with_gap(es, cal)
        for h in hs:
            key = C.base_key(h, scope)
            y = key["y"].to_numpy(float)
            m0 = V.m17(key, V.qlike(y, np.exp(key["lb0"].to_numpy(float))), yrs)
            mk, nk = m17_k1(key, evs, cl, yrs)

            def add(mut, val, n, note=""):
                rows.append(dict(scope=scope, h=h, mutant=mut, m17=val, n_rows=n, adv_pct=100 * (1 - val / m0), d_vs_k1_pp=100 * (1 - val / m0) - 100 * (1 - mk / m0), note=note))
            add("honest K1", mk, nk)
            add("pit: объявление позже d допущено", *m17_k1(key, evs, cl, yrs, pit=False))
            j = np.searchsorted(cal, evs["gap"].to_numpy("datetime64[ns]"))
            for k, nm in ((-1, "gap_m1"), (1, "gap_p1")):
                jj = j + k
                okk = (jj >= 0) & (jj < len(cal))
                add(f"{nm}: отсечка {k:+d} сессия", *m17_k1(key, evs[okk].assign(gap=pd.DatetimeIndex(cal[jj[okk]])), cl, yrs))
            add("units: VTBR до консолидации", *m17_k1(key, V.with_gap(es_nounit, cal), cl, yrs))
            add("agg: 7 агрегаторных в наборе", *m17_k1(key, V.with_gap(ea, cal), cl, yrs))
            add("price_tp: P дня t⁺", *m17_k1(key, evs, cl, yrs, price_at="tp"))
            # open_gap: g = фактический ночной разрыв ln(open t⁺ / close d) на строках событий
            g2 = V.g2_rows(key, evs, cl)
            idx = np.flatnonzero(g2 > 0)
            o = np.array([op.get((t, d), np.nan) for t, d in zip(key["ticker"].to_numpy()[idx], key["tp"].to_numpy()[idx])], float)
            p = np.array([cl.get((t, d), np.nan) for t, d in zip(key["ticker"].to_numpy()[idx], pd.DatetimeIndex(key["date"].to_numpy()[idx]))], float)
            gr = np.zeros(len(key))
            gr[idx] = np.where(np.isfinite(np.log(o / p)), np.log(o / p) ** 2, 0.0)
            add("open_gap: g из фактического открытия (оракул)", V.m17(key, V.qlike(y, np.exp(V.layer(key["lb0"].to_numpy(float), gr))), yrs), int((gr > 0).sum()))
            # закон об АО (ст. 42 п. 3): реестр — 10…20 дней после решения ОСА; при «реестр − d ≤ 10 дн.» сумма и дата утверждены к d
            kk = key[["date", "ticker", "tp"]].reset_index(drop=True).assign(i=np.arange(len(key)))
            mm = kk.merge(evs, left_on=["ticker", "tp"], right_on=["ticker", "gap"])
            far = mm[(mm["record"] - mm["date"]).dt.days > 10]["i"].to_numpy(int)
            g2l = g2.copy()
            g2l[far] = 0.0
            add("legal: только строки «реестр − d ≤ 10 дн.»", V.m17(key, V.qlike(y, np.exp(V.layer(key["lb0"].to_numpy(float), g2l))), yrs), int((g2l > 0).sum()), "сумма и реестр утверждены ОСА к d по закону")
            if scope == "full":
                bad = mm[((mm["ticker"] == "TATN") & (mm["record"] == "2024-07-09")) | ((mm["ticker"] == "PHOR") & (mm["record"] == "2025-06-09"))]
                bad = bad[(bad["record"] - bad["date"]).dt.days > 20]["i"].to_numpy(int)
                g2t = g2.copy()
                g2t[bad] = 0.0
                add("full: без строк TATN 2024-07-09 и PHOR 2025-06-09 при реестр − d > 20 дн.", V.m17(key, V.qlike(y, np.exp(V.layer(key["lb0"].to_numpy(float), g2t))), yrs), int((g2t > 0).sum()), "реестр/сумма менялись после рекомендации")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mut_own.csv", index=False)
    print(df.to_string(float_format=lambda x: f"{x:.5f}"))
    return df


def synthetic() -> list:
    """Свой известный ответ: каждый мутант меняет g² на синтетике (бумага A, 60 сессий, событие в сессии 30)."""
    cal = pd.bdate_range("2019-03-01", periods=60).to_numpy("datetime64[ns]")
    key = pd.DataFrame({"date": pd.to_datetime(cal[:59]), "ticker": "A", "tp": pd.to_datetime(cal[1:])})
    cl = pd.Series(100.0 + np.arange(60), index=pd.MultiIndex.from_arrays([["A"] * 60, pd.to_datetime(cal)]))
    ev = pd.DataFrame({"ticker": ["A"], "record": [pd.Timestamp(cal[31])], "dps": [10.0], "ann": [pd.Timestamp(cal[10])]})
    evg = V.with_gap(ev, cal)
    res = []
    hon = V.g2_rows(key, evg, cl)
    i = int(np.flatnonzero(hon > 0)[0])
    res.append(("известный ответ: гэп = реестр − 1 сессия (T+2), P = закрытие d", evg["gap"].iloc[0] == pd.Timestamp(cal[30]) and abs(hon[i] - np.log(1 - 10 / 129.0) ** 2) < 1e-15))
    late = evg.assign(ann=pd.Timestamp(cal[45]))
    res.append(("pit: объявление после d — честный 0, мутант > 0", (V.g2_rows(key, late, cl) > 0).sum() == 0 and (V.g2_rows(key, late, cl, pit=False) > 0).sum() == 1))
    res.append(("gap ±1: строка слоя сдвигается", int(np.flatnonzero(V.g2_rows(key, evg.assign(gap=pd.Timestamp(cal[29])), cl) > 0)[0]) != i))
    res.append(("price_tp: g² по P(t⁺) ≠ честному", abs(V.g2_rows(key, evg, cl, price_at="tp")[i] - hon[i]) > 1e-8))
    return res


def main(a: list) -> int:
    OUT.mkdir(exist_ok=True)
    if a[:1] == ["--author"]:
        return author(a[1])
    if a == ["--own"]:
        own()
        for n, okk in synthetic():
            print(("ок  " if okk else "НЕТ ") + n)
        return 0
    if a == ["--all"]:
        rows = []
        for n in MU.NAMES:
            r = subprocess.run([sys.executable, "-W", "ignore", str(Path(__file__)), "--author", n], capture_output=True, text=True, cwd=V.ROOT)
            line = [x for x in r.stdout.splitlines() if x.startswith("MUT ")]
            print(line[-1] if line else f"MUT {n}: нет строки итога; rc {r.returncode}; {r.stderr[-400:]}")
            rows.append(dict(mutant=n, line=line[-1] if line else "", rc=r.returncode))
        pd.DataFrame(rows).to_csv(OUT / "mut_author.csv", index=False)
        df = own()
        syn = synthetic()
        for n, okk in syn:
            print(("ок  " if okk else "НЕТ ") + n)
        hon = df[df["mutant"] == "honest K1"].set_index(["scope", "h"])["m17"]
        changed = all(abs(r.m17 - hon[(r.scope, r.h)]) > 0 for r in df.itertuples() if r.mutant.split(":")[0] in ("gap_m1", "gap_p1", "units", "agg", "price_tp", "open_gap") and r.scope == "dev")
        pit_full = abs(df[(df["scope"] == "full") & (df["h"] == 22) & df["mutant"].str.startswith("pit")]["m17"].iloc[0] - hon[("full", 22)]) > 0
        caught = sum(bool(r["line"]) and "упало 0," not in r["line"] for r in rows)
        print(f"мутантов автора поймано тестами: {caught} из {len(rows)}")
        good = changed and pit_full and all(okk for _, okk in syn) and all(r["line"] for r in rows)
        print("G6 OK" if good else "G6 FAIL")
        return 0 if good else 1
    raise SystemExit("нужен --author NAME | --own | --all")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
