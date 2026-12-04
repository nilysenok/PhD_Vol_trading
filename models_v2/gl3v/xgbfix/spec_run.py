"""Лист С: CLI. `--write` (csv + md), `--check` (сверка с пересборкой, ничего не пишет), `--gate G1|G2|G3|G4|G6|G7|G9` (читает csv, печатает доказательство).
Любой другой аргумент и запуск без аргумента — отказ rc 2, ничего не пишется. `python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --check`."""
from __future__ import annotations

import io
import re
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common.data import ROOT

DIR = ROOT / "docs/plany/xgb/spec"
MD, KEY, REP = DIR / "SPEC_SRAVNENIE.md", DIR / "KLYUCH_CHISLA.md", DIR / "OTCHET.md"
NAMES = ("S0_Y", "S1_GIPERPARAMETRY", "S1_PROISHOZHDENIE", "S1_RYAD", "S1_D1_PECHAT", "S2_GODY", "S2_ITOG", "S2_2019", "S2_BUMAGI", "S3_DM", "S4_PARA", "S5_PROTIV_HARJ",
         "S6_KAL_RYADY", "S6_KAL_PARA", "S6_KAL_PRAVILO", "S7_BEZ2022", "S_UTECHKI", "S_OTBOR", "S_CELI", "VHODY_SHA")  # с S6 — дополнение 04.12 (круг 2)
G2_EXPECT = (("cur", 1, 0.3686), ("cur", 5, 0.6228), ("cur_i5", 5, 0.6230), ("cur", 22, 1.0550))  # PRAVILA разд. 3, гейт G2


def read_tables(d=DIR) -> dict:
    return {n: pd.read_csv(d / f"{n}.csv") for n in NAMES}


def csv_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, lineterminator="\n")


def same(a: pd.DataFrame, b: pd.DataFrame) -> str | None:
    """None — таблицы совпадают (числа до 1e-9 относительно, текст — точно); иначе описание расхождения."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return f"форма {a.shape} против {b.shape} или столбцы"
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            if not np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True):
                return f"столбец {c}: числа расходятся"
        elif not (a[c].fillna("").astype(str) == b[c].fillna("").astype(str)).all():
            return f"столбец {c}: текст расходится"
    return None


def write() -> int:
    from . import spec_md, spec_tables
    tb = spec_tables.build_all()
    DIR.mkdir(parents=True, exist_ok=True)
    for n, df in tb.items():
        (DIR / f"{n}.csv").write_text(csv_text(df), encoding="utf-8")
    T = read_tables()
    MD.write_text(spec_md.render(T), encoding="utf-8")
    KEY.write_text(spec_md.render_key(T), encoding="utf-8")
    print(f"записано: {len(tb)} csv + SPEC_SRAVNENIE.md + KLYUCH_CHISLA.md")
    return 0


def check() -> int:
    """Пересборка из рядов и сверка csv, md (из csv на диске) и ключевой таблицы; ничего не пишет."""
    from . import spec_facts, spec_md, spec_tables
    tb, bad = spec_tables.build_all(), []
    disk = read_tables()
    bad += spec_facts.sha_diff(disk["VHODY_SHA"], tb["VHODY_SHA"])  # какой вход изменился — отдельным сообщением
    for n, df in tb.items():
        e = same(pd.read_csv(io.StringIO(csv_text(df))), disk[n]) if n != "VHODY_SHA" else None
        if e:
            bad.append(f"{n}.csv: {e}")
    for path, text in ((MD, spec_md.render(disk)), (KEY, spec_md.render_key(disk))):
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            bad.append(f"{path.name}: не равен сборке из csv")
    print("; ".join(bad) if bad else f"сверено: {len(tb)} csv + 2 md")
    return 1 if bad else 0


def gate(g: str) -> int:
    T, fails = read_tables(), []

    def line(ok, msg):
        print(("ok   " if ok else "FAIL ") + msg)
        if not ok:
            fails.append(msg)
    if g == "G1":
        P = T["S1_D1_PECHAT"]
        for r in P[P["kind"].str.startswith("D1")].itertuples():
            line(r.abs_diff <= r.tol, f"h{int(r.h)}: D1 {r.computed:.4f}, печать {r.print:.3f}, |Δ| {r.abs_diff:.4f} ≤ {r.tol}")
    elif g == "G2":
        I = T["S2_ITOG"]
        for k, h, v in G2_EXPECT:
            x = float(I[(I["spec"] == k) & (I["h"] == h)]["M17"].iloc[0])
            line(round(x, 4) == v, f"{k} h{h}: М17 full {x:.6f} → {round(x, 4):.4f}, ожидалось {v:.4f}")
    elif g == "G4":
        d = T["S3_DM"]
        m = d[d["main"] == "да"]
        have = m[np.isfinite(m["dm_hln"])]
        line(len(m) == 6, f"основных строк {len(m)} (ожидалось 6)")
        line(len(have) == 6, f"основных строк со статистикой DM: {len(have)} из 6; без ряда: " + ", ".join(f"{r.spec} h{int(r.h)} ({r.base_id})" for r in m[~np.isfinite(m['dm_hln'])].itertuples()))
        line(bool(np.isfinite(have["p_holm"]).all()) and len(have) > 0, f"p по Холму (m = 6) есть у каждой из {len(have)} строк со статистикой")
        ref = d[(d["main"] == "нет") & (d["status"] == "ок")]
        print(f"справочных строк с расчётом: {len(ref)} (простая R14, печатный HAR-J, окна 2022–2025 и 2019, UPR8.XG5.I5)")
    elif g == "G6":
        for r in T["S0_Y"].itertuples():
            line(r.share_equal == 1.0 and r.max_abs == 0.0, f"h{int(r.h)} {r.compare}: общих {r.n_common}, доля {r.share_equal:.6f}, макс. расхождение {r.max_abs}")
    elif g == "G7":
        h, p = T["S1_GIPERPARAMETRY"], T["S1_PROISHOZHDENIE"]
        empty = int(h["source_value"].isna().sum() + h["source_docx"].isna().sum() + p["source"].isna().sum() + (p["source"].astype(str).str.strip() == "").sum())
        line(empty == 0, f"ячеек {len(h)}, проверок {len(p)}, пустых источников {empty}")
        print("вердикты проверок: " + "; ".join(f"{r.id} {r.verdict}" for r in p.itertuples()))
    elif g == "G10":
        from . import spec_tables as ST
        d, dm, (tgt, tsrc) = T["S5_PROTIV_HARJ"], T["S3_DM"], ST.targets_vs_harj()
        diff = []
        for r in d.itertuples():
            for b in ST.BASES:
                x = dm[(dm["spec"] == r.spec) & (dm["h"] == r.h) & (dm["base"] == b) & (dm["window"] == "full")].iloc[0]
                diff += [f"{r.spec} h{int(r.h)} {b} {c}" for c in ("rel_pct", "p_one", "p_two", "n_rows") if not np.isclose(getattr(r, f"{b}_{c}"), x[c], rtol=1e-12, atol=0, equal_nan=True)]
            line(r.target_pct == tgt[int(r.h)] and r.target_source == tsrc, f"{r.spec} h{int(r.h)}: цель {r.target_pct:+.1f} % = документ ({tsrc})")
        line(len(d) == 6 and not diff, f"строк 6 (2 спецификации × 3 горизонта), расхождений с S3_DM (full, rel_pct, p_one, p_two, n_rows): {len(diff)} {diff}")
    elif g == "G11":
        p, hc = T["S1_PROISHOZHDENIE"].set_index("id"), T["S1_GIPERPARAMETRY"]
        num = hc[hc["in_docx"].isin(["да", "нет"]) & hc["docx_range"].str.match(r"^[\d.]+-[\d.]+$")]
        line(int((num["in_docx"] == "нет").sum()) == 10 and len(num) == 24, f"params_h*.json вне диапазона таблицы 2.6: {int((num['in_docx'] == 'нет').sum())} из {len(num)}")
        line(int((num["best_in_docx"] == "нет").sum()) == 8, f"best_params.json вне диапазона: {int((num['best_in_docx'] == 'нет').sum())} из {len(num)}")
        print("C15:", p.loc["C15", "observed"])
        print("C16:", p.loc["C16", "observed"])
        line(p.loc["C16", "verdict"] == "подтверждается", f"C16 {p.loc['C16', 'verdict']}; источник: {p.loc['C16', 'source']}")
        line(p.loc["C09", "verdict"].startswith("не пересчитано"), f"C09 {p.loc['C09', 'verdict']}: {p.loc['C09', 'source']}")
    elif g == "G9":
        have = (MD.read_text(encoding="utf-8") + KEY.read_text(encoding="utf-8"))
        nums = sorted(set(re.findall(r"\d+,\d+", REP.read_text(encoding="utf-8"))))
        miss = [n for n in nums if n not in have]
        line(not miss, f"чисел с запятой в OTCHET.md: {len(nums)}, не найдено в таблицах: {miss}")
        J = DIR / "ZHURNAL_spec.md"
        line(J.exists() and bool(re.search(r"\d\d:\d\d:\d\d", J.read_text(encoding="utf-8"))), "журнал есть, время по date указано")
    else:
        from . import spec_gates2  # noqa: PLC0415 — гейты дополнения 04.12 (круг 2)
        return spec_gates2.gate(g, T)
    return 1 if fails else 0


def main(argv: list) -> int:
    if argv == ["--write"]:
        return write()
    if argv == ["--check"]:
        return check()
    if len(argv) == 2 and argv[0] == "--gate":
        return gate(argv[1])
    print("использование: --write | --check | --gate G1|G2|G4|G6|G7|G9|G10|G11|G17|G18|G19|G20|G21|G22|G23", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
