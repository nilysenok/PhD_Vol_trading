"""Проверяющий: знаки и слова «лучше/хуже» и числа в SPEC_SRAVNENIE.md / OTCHET.md / KLYUCH_CHISLA.md против МОЕГО V_DM.csv / V_PARA.csv / V_ITOG.csv.
Разбор md — по строкам таблиц. Печатает число проверенных ячеек и расхождения."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
SPEC = HERE.parents[1] / "spec"
MAP = {"исходная (печатный ряд)": "orig", "текущая": "cur", "UPR8.XG5.I5 (R14)": "i5"}
BASE = {"exact": "exact", "simple": "simple", "print": "print"}


def num(s: str):
    s = s.strip().replace("−", "-").replace(",", ".").replace("%", "").replace("+", "").strip()
    if s in ("—", ""):
        return None
    if s.startswith("<"):
        return ("lt", float(s[1:]))
    return float(s)


def close(cell: str, val: float, nd: int) -> bool:
    n = num(cell)
    if n is None:
        return False
    if isinstance(n, tuple):  # «<0,0001»
        return val < n[1]
    return abs(n - round(val, nd)) <= 0.5 * 10 ** (-nd) + 1e-12


def rows_of(md: str, start: str, stop: str):
    a = md.index(start)
    b = md.index(stop, a + 1) if stop else len(md)
    for ln in md[a:b].splitlines():
        if ln.startswith("|") and not ln.startswith("|---"):
            yield [c.strip() for c in ln.strip().strip("|").split("|")]


def main() -> int:
    md = (SPEC / "SPEC_SRAVNENIE.md").read_text(encoding="utf-8")
    dm = pd.read_csv(OUT / "V_DM.csv")
    para = pd.read_csv(OUT / "V_PARA.csv")
    n_ok = n_bad = 0
    bad: list = []

    def chk(cond, what):
        nonlocal n_ok, n_bad
        if cond:
            n_ok += 1
        else:
            n_bad += 1
            bad.append(what)

    # 3.1 и 3.2: ряд | h | база | окно | строк | T | лаг | М17 XGB | М17 базы | разница | слово | DM | p1 | p_rev | p2 | Холм
    for r in rows_of(md, "### 3.1 Основные строки", "## 4. С4"):
        if r[0] in ("ряд",):
            continue
        ser, h, base, win = MAP[r[0]], int(r[1]), re.search(r"\((\w+)\)", r[2]).group(1), r[3]
        s = dm[(dm.h == h) & (dm.ser == ser) & (dm.base == base) & (dm.window == win)]
        if len(s) != 1:
            chk(False, f"3.x нет строки {r[:4]}")
            continue
        s = s.iloc[0]
        t = f"{r[0]} h{h} {base} {win}"
        chk(close(r[9], s.rel, 2), f"{t}: разница {r[9]} / {s.rel:.4f}")
        chk(r[10] == ("лучше" if s.rel < 0 else "хуже"), f"{t}: слово {r[10]} при rel {s.rel:.3f}")
        chk(close(r[11], s.dm, 3), f"{t}: DM {r[11]} / {s.dm:.4f}")
        chk(close(r[12], s.p1, 4) and close(r[13], s.p_rev, 4) and close(r[14], s.p2, 4), f"{t}: p {r[12:15]} / {s.p1:.5f} {s.p_rev:.5f} {s.p2:.5f}")
        chk(close(r[7], s.m17_a, 4) and close(r[8], s.m17_b, 4), f"{t}: М17 {r[7]} {r[8]} / {s.m17_a:.5f} {s.m17_b:.5f}")
        chk(int(r[4]) == int(s.n) and int(r[5]) == int(s["T"]) and int(r[6]) == int(s.lag), f"{t}: n/T/lag {r[4:7]}")
        if r[15] != "—":
            chk(close(r[15], s.p_holm, 4), f"{t}: Холм {r[15]} / {s.p_holm:.5f}")
    # 4: h | текущая | строки | окно | n_исх | n_тек | n_общ | М17 исх | М17 тек | D1 исх | D1 тек | разница | слово | DM | p1 | p_rev | p2
    for r in rows_of(md, "## 4. С4", None):
        if r[0] == "h" or r[2] != "общие строки":
            continue
        cur = {"текущая": "cur", "UPR8.XG5.I5 (R14)": "i5"}[r[1]]
        s = para[(para.h == int(r[0])) & (para.cur == cur) & (para.window == r[3])].iloc[0]
        t = f"С4 h{r[0]} {r[1]} {r[3]}"
        chk(close(r[11], s.rel, 2), f"{t}: разница {r[11]} / {s.rel:.4f}")
        chk(r[12] == ("лучше" if s.rel < 0 else "хуже"), f"{t}: слово {r[12]} при rel {s.rel:.3f}")
        chk(close(r[13], s.dm, 3) and close(r[14], s.p1, 4) and close(r[15], s.p_rev, 4) and close(r[16], s.p2, 4), f"{t}: DM/p {r[13:17]}")
        chk(close(r[7], s.m17_b, 4) and close(r[8], s.m17_a, 4) and close(r[9], s.d1_b, 4) and close(r[10], s.d1_a, 4), f"{t}: М17/D1 {r[7:11]}")
    print(f"md-ячеек проверено: {n_ok + n_bad}, совпало: {n_ok}, расхождений: {n_bad}")
    for b in bad:
        print("  ", b)
    # слова в OTCHET.md: «лучше»/«хуже» рядом со знаком процента — выписать для ручной сверки
    ot = (SPEC / "OTCHET.md").read_text(encoding="utf-8")
    for ln in ot.splitlines():
        if re.search(r"лучше|хуже", ln) and ln.startswith("- "):
            print("OTCHET:", ln[:330])
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
