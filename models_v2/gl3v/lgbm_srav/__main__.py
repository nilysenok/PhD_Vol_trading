"""`python3 -m models_v2.gl3v.lgbm_srav --write | --check` — таблица LightGBM против HAR-J K11.Jl15 (только чтение готовых рядов)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from . import bag, render, run, spec
from .spec import SravError


def outputs(res: dict, bag_res: dict | None = None) -> dict:
    """Файлы результата; `bag_res` (`bag.build`, В21-ITOG) добавляет раздел 7 к `SRAV_HARJ.md` и два файла `SRAV_BAG*.csv`."""
    md = render.md_text(res) + ("\n" + bag.md_section(bag_res, res["rows"]) if bag_res else "")
    out = {spec.OUT_CSV: render.csv_text(res["rows"], render.CSV_COLS), spec.OUT_SVERKA: render.csv_text(res["sverka"], render.SV_COLS), spec.OUT_MD: md}
    if bag_res:
        out |= {bag.OUT_CSV: render.csv_text(bag_res["rows"], render.CSV_COLS), bag.OUT_SVERKA: render.csv_text(bag_res["sverka"], render.SV_COLS)}
    return out


def live_commit(root: Path) -> str:
    """Коммит ветки HAR-J (только чтение: `git rev-parse HEAD`); пусто, если копии нет."""
    r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else ""


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--gl3v-root", default=str(spec.GL3V_ROOT), help="корень данных ряда h5 (манифест FIX)")
    ap.add_argument("--harj-root", default=str(spec.HARJ_ROOT), help="копия ветки HAR-J (только чтение)")
    a = ap.parse_args(argv)
    if a.write == a.check:
        ap.error("нужен ровно один из --write / --check")
    try:
        res = run.build(gl3v=Path(a.gl3v_root), harj_root=Path(a.harj_root))
        run.refuse_if_bad(res)
        bag_res = bag.build(harj_root=Path(a.harj_root))
        bag.refuse_if_bad(bag_res)
    except SravError as e:
        print(f"ОТКАЗ: {e}")
        return 1
    out = outputs(res, bag_res)
    rec = res["src"][1]["commit"]
    if live_commit(Path(a.harj_root)) not in ("", rec):
        print(f"ПРЕДУПРЕЖДЕНИЕ: HEAD ветки HAR-J {live_commit(Path(a.harj_root))} не равен записанному {rec} (sha рядов проверены)")
    if a.write:
        for p, t in out.items():
            p.write_text(t, encoding="utf-8")
        print("записаны:", ", ".join(str(p.relative_to(spec.REPO)) for p in out))
        return 0
    bad = [p.name for p, t in out.items() if not p.is_file() or p.read_text(encoding="utf-8") != t]
    print("OK: файлы совпадают с пересчётом, sha рядов проверены" if not bad else f"РАСХОЖДЕНИЕ: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
