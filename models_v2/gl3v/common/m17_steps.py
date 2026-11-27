"""М17 по всем сохранённым рядам прежних циклов 1–3 (Ж-313 п. 4; Р3-M17ALL): `M17/M17_STEPS.csv`, `M17/M17_STEPS.md`.

CLI: `python3 -W ignore -m models_v2.gl3v.common.m17_steps --write | --check`. Любой другой аргумент — отказ (rc 2), ничего не пишется.
Только чтение рядов, без переобучения и без выбора. Окна: dev — строго t⁺ ≤ 31.12.2021 (`m17_extra.strict`, толкование (18)), full — 2017–2025.
Окно считается, только если ряд покрывает все его годы; иначе окно пропущено (число пропусков — в `.md`). Бумаг не 17 — строка с причиной, без М17.
`--check` пересчитывает ряды, перечисленные в имеющемся `M17_STEPS.csv`, и сверяет оба файла; новые файлы на диске только печатает (класс № 178/215).
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

from . import evalq, m17, m17_extra, m17_steps_src as src
from .data import ROOT
from .m17_table import WINDOWS, _own_L

OUT = ROOT / "docs/otchety/gl3v/M17"
CSV, MD = OUT / "M17_STEPS.csv", OUT / "M17_STEPS.md"
COLS = ["id", "team", "cycle", "scope", "h", "window", "M17", "D1", "n_tickers", "n_rows", "n_seeds", "accepted", "in_reestr", "status", "note", "file"]
DEV, FULL = "dev", "full"
ZERO = 1e-12  # потеря бумаги-дня ≤ ZERO — прогноз равен факту


def cycle_of(sid: str, hit) -> str:
    if hit:
        return str(hit[1])
    m = re.match(r"^T3c(\d)\.", sid) or re.match(r"^T[1-4]-C(\d)-", sid)
    return m[1] if m else ("итог" if "FULL" in sid else "—")


def _rel(p: Path) -> str:
    return str(p.relative_to(ROOT)) if p.is_absolute() and ROOT in p.parents else str(p)


def _base(sp, idx, acc) -> dict:
    hit, how = src.reestr_of(sp.id, idx)
    return {"id": sp.id, "team": sp.team, "cycle": cycle_of(sp.id, hit), "scope": hit[2] if hit else "—", "h": sp.h, "window": "—", "M17": None,
            "D1": None, "n_tickers": None, "n_rows": None, "n_seeds": len(sp.files), "accepted": src.accepted(sp.id, sp.h, acc),
            "in_reestr": "да" if hit else how, "status": "", "note": "", "file": _rel(sp.files[0][1]) if sp.files else "—"}


def window_row(base: dict, L: pd.DataFrame, w: str) -> dict | None:
    """Строка окна `w` по таблице потерь `L` (столбец `a`); None — ряд не покрывает годы окна."""
    years = WINDOWS[w]
    if not set(years) <= set(L["year"].unique()):
        return None
    sub = L[L["year"].isin(years)]
    r = base | {"window": w, "n_rows": len(sub), "n_tickers": sub["ticker"].nunique()}
    try:
        T = m17.per_ticker(L, ["a"], years)
        r["M17"] = float(m17.m17(T)["a"])
        r["D1"] = float(evalq.d1(L, ["a"], years)["a"])
        r["status"] = "ок"
        z = float((sub["a"] < ZERO).mean())
        r["note"] = f"предупреждение: потеря ≈ 0 в {z:.0%} строк (f ≡ rv): ряд содержит цель, М17 не результат прогноза" if z >= 0.5 else ""
    except m17.M17Refusal as e:
        r["status"] = f"М17 не считается: {e}"
    return r


def series_rows(sp, idx: dict, acc: dict, strict=m17_extra.strict, loader=src.load_frame) -> tuple:
    """(строки, пропущено окон по покрытию) одного ряда."""
    base = _base(sp, idx, acc)
    if sp.reason:
        return [base | {"status": sp.reason}], 0
    try:
        L = _own_L([loader(p) for _, p in sp.files])
    except (ValueError, OSError, KeyError, evalq.KeyMismatch) as e:
        why = "несколько строк на один ключ (дата, бумага) — не лента прогнозов" if "дубли" in str(e) else str(e)
        return [base | {"status": f"ряд не читается/не выравнивается: {why}"}], 0
    rows, skipped = [], 0
    for w in (DEV, FULL):
        r = window_row(base, strict(L, sp.h) if w == DEV else L, w)
        if r:
            rows.append(r)
        else:
            skipped += 1
    if not rows:
        ys = sorted(L["year"].unique())
        return [base | {"status": f"ряд не покрывает окна dev (2017–2021) и full (2017–2025): годы {ys[0]}–{ys[-1]}" if ys else "пустой ряд"}], 0
    return rows, skipped


def build(only: set | None = None, root: Path = src.R, strict=m17_extra.strict) -> dict:
    idx, acc = src.reestr_index(), src.accepted_map()
    specs = src.merged(src.discover(root))
    if only is not None:
        specs = [s for s in specs if (s.team, s.id, s.h) in only]
    rows, skipped, paths = [], 0, []
    for sp in specs:
        r, k = series_rows(sp, idx, acc, strict)
        rows += r
        skipped += k
        paths += [p for _, p in sp.files]
    df = pd.DataFrame(rows, columns=COLS)
    sha = hashlib.sha256("\n".join(sorted(f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}" for p in set(paths))).encode()).hexdigest()
    return {"df": df, "specs": specs, "skipped": skipped, "sha": sha, "n_files": len(set(paths))}


def _f(x, nd: int = 4) -> str:
    return "—" if x is None or x != x else f"{x:.{nd}f}"


def render(res: dict) -> str:
    from .m17_steps_md import document
    return document(res, _f)


def outputs(res: dict) -> dict:
    return {"M17_STEPS.csv": res["df"].to_csv(index=False, float_format="%.6f"), "M17_STEPS.md": render(res)}


def cmd_write() -> int:
    res = build()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in outputs(res).items():
        (OUT / name).write_text(text, encoding="utf-8")
        print(f"записан {name}")
    print(f"строк {len(res['df'])}; рядов {len(res['specs'])}; файлов {res['n_files']}")
    return 0


def cmd_check() -> int:
    if not CSV.exists() or not MD.exists():
        print("ОТКАЗ: нет M17_STEPS.csv или M17_STEPS.md (нужен --write)")
        return 1
    old = pd.read_csv(CSV, dtype=str, keep_default_na=False)
    only = {(r["team"], r["id"], int(r["h"])) for _, r in old.iterrows()}
    res = build(only)
    new_ids = {(s.team, s.id, s.h) for s in src.merged(src.discover())} - only
    print(f"рядов в сводке {len(only)}; новых рядов на диске вне сводки (не проверяются): {len(new_ids)}")
    bad = [n for n, t in outputs(res).items() if (OUT / n).read_text(encoding="utf-8") != t]
    if bad:
        print("ОТКАЗ: расходится с пересборкой: " + ", ".join(bad))
        return 1
    print("сверка ок")
    return 0


def main(argv: list) -> int:
    cmds = {"--write": cmd_write, "--check": cmd_check}
    if len(argv) != 1 or argv[0] not in cmds:
        print(f"использование: python3 -W ignore -m models_v2.gl3v.common.m17_steps {' | '.join(cmds)} (неизвестный аргумент: {argv})", file=sys.stderr)
        return 2
    return cmds[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
