"""Раздел 6, дополнения круга 2 (лист h5): В2 обеих версий рядом, наборы входов, фраза о различии из p, 2019 (четыре ряда и цель),
что нужно в коде выпуска для `LAD.*`, входы вне git, снимок. Числа — из csv листа h5 и TSELI.csv."""
from __future__ import annotations

from collections import Counter

from . import itog_text as T
from .itog_base import Data, dec, intf, md_table, pct

H5 = "h5/"
SER = (("XL6K1", "XL6·К1"), ("I5K1", "I5·К1"))
B2L = (("loss_dev_pct", "потеря dev к K2, %"), ("tickers_ok", "бумаг в пределах порога"), ("years_ok", "лет в пределах порога"), ("crisis_pct", "кризис 2020-02…04, %"),
       ("max_ticker_pct", "наибольшая потеря бумаги, %"), ("max_year_pct", "наибольшая потеря года, %"), ("m17_full", "М17 full"), ("b2_pass", "В2 пройдена"))
LAB19 = {"XL6K1": "XL6·К1", "I5K1": "UPR8.XG5.I5·К1", "D1K1": "T2S2.D1·К1", "HARJ_EXACT": "точная HAR-J R14 (КЛ1)"}
WIN = {"dev": "dev", "full": "full (основное)", "full_strict": "full (строгое)", "y2019": "2019", "y2022_2025": "2022–2025"}


def b2_value(D: Data, key: str, row, n: dict) -> str:
    x = D.num(row, "value")
    if x is None:
        return D.gap_text(row)
    if key == "b2_pass":
        return T.yes_no(x == 1)
    if key in ("tickers_ok", "years_ok"):
        return f"{intf(x)} из {n['ticker' if key == 'tickers_ok' else 'year']}"
    return dec(x, 4) if key == "m17_full" else pct(x, 3, True)


def b2_pair_table(D: Data) -> list[str]:
    allr = D.table(H5 + "h5_b2cmp.csv")
    cnt = {s: {k: sum(r["series"] == s and r["kind"] == k for r in allr) for k in ("ticker", "year")} for s, _ in SER}
    rows = []
    for key, label in B2L:
        cells = [b2_value(D, key, D.one(H5 + "h5_b2cmp.csv", kind="item", series=s, key=key), cnt[s]) for s, _ in SER]
        rows.append([label] + cells)
    return md_table(["показатель"] + [n for _, n in SER], rows)


def b2_outside(D: Data) -> list[str]:
    out = []
    for s, name in SER:
        bad = [r for r in D.table(H5 + "h5_b2cmp.csv") if r["series"] == s and r["kind"] in ("year", "ticker") and r["ok"] == "0"]
        years = ", ".join(f"{r['key']} ({pct(float(r['value']), 3, True)})" for r in bad if r["kind"] == "year")
        ticks = ", ".join(f"{r['key']} ({pct(float(r['value']), 3, True)})" for r in bad if r["kind"] == "ticker")
        parts = ([f"годы вне порога: {years}"] if years else []) + ([f"бумаги вне порога: {ticks}"] if ticks else [])
        out.append(f"- {name}: " + ("; ".join(parts) or "все годы и все бумаги в пределах порога") + ".")
    return out


def input_sets(D: Data) -> tuple[list[str], list[str]]:
    rows = D.table(H5 + "h5_inputs.csv")
    lines, table = [], []
    for s, name in SER:
        sub = [r for r in rows if r["series"] == s]
        sets = {}
        for r in sorted(sub, key=lambda r: int(r["set_no"])):
            sets.setdefault(r["features"], r["set_no"])
        n_tr = len({(r["anchor"], r["seed"]) for r in sub})
        lines.append(f"- {name}: различных наборов входов {len(sets)} на {n_tr} обучений (якорь × зерно)" + ("; один перечень на все обучения" if len(sets) == 1 else "; отбор заново на каждом якоре и зерне") + ".")
        if len(sets) > 1:
            cnt = Counter(r["set_no"] for r in sub)
            table += [[name, no, f.replace("+", ", "), cnt[no]] for f, no in sets.items()]
    return lines, (md_table(["версия", "набор", "входы", "обучений"], table) if table else [])


def dm_sentence(D: Data) -> str:
    ok, no = [], []
    for r in D.find(H5 + "h5_dm.csv", ref="I5K1"):
        p = D.num(r, "p_two")
        if p is not None:
            (ok if p < T.ALPHA else no).append(WIN.get(r["window"], r["window"]))
    parts = []
    if no:
        parts.append(f"различие не подтверждено (p двуст. ≥ {dec(T.ALPHA, 2)}) в окнах: {', '.join(no)}")
    if ok:
        parts.append(f"различие подтверждено (p двуст. < {dec(T.ALPHA, 2)}) в окнах: {', '.join(ok)}")
    return "XL6·К1 против I5·К1: " + "; ".join(parts) + "."


def y2019_block(D: Data) -> list[str]:
    goal = D.goal("test2019", 5)
    rows = []
    for r in D.table(H5 + "h5_y2019.csv"):
        m = D.num(r, "m17_year")
        dev = T.dev_pct(m, goal) if None not in (m, goal) else None
        p = (r.get("p_two_harj") or "").strip()
        base = r["series"] == "HARJ_EXACT"
        rows.append([LAB19.get(r["series"], r["series"]), D.d(r, "m17_year"), "?" if dev is None else T.goal_rel(dev), "— (база)" if base else D.pc(r, "vs_harj_pct", 3, True),
                     D.p(r, "p_two_harj") if p else "—"])
    out = md_table(["ряд (окно full, год даты прогноза 2019)", "М17 года", f"к цели теста 2019 ({dec(goal, 3) if goal else '?'})", "к точной HAR-J, %", "p двуст. (DM к точной HAR-J)"], rows)
    return out + ["", "Строка точной HAR-J — база сравнения; p двуст. у D1·К1 в csv листа нет."]


def release_block(D: Data) -> list[str]:
    rows = D.table(H5 + "h5_release.csv")
    out = [f"- {r['n']}. {r['item']} — {r['verdict']}." for r in rows]
    return out + ["", "Для каждого пункта: путь:строки, что вернул код выпуска, что нужно, чем проверить — `docs/plany/xgb/h5/ZAMOROZKA.md`, раздел 10. Код выпуска листом h5 не правился."]


def outside_line(D: Data) -> str:
    out = D.table(H5 + "h5_outside.csv")
    cp = D.table(H5 + "h5_copies.csv")
    differ = sum("иной: —" not in r["copies"] for r in cp)
    return (f"Входы вне git (`ZAMOROZKA.md`, раздел 11): {sum(r['in_git'] == 'нет' for r in out)} из {len(out)} файлов не в git; символьных ссылок {sum(r['symlink'] == 'да' for r in out)}; "
            f"файлов с иным содержимым в других копиях: {differ} из {len(cp)}.")


def snap_line(D: Data) -> str:
    c = Counter(r["kind"] for r in D.table(H5 + "h5_snap.csv"))
    return "Снимок входов выпуска на момент сборки пакета (`h5_snap.csv`): " + ", ".join(f"{k} — {v}" for k, v in c.items()) + "; текущее состояние — `h5_main --gotovnost`."
