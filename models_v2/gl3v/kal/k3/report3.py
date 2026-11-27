"""Генератор Р3-KAL3: `register` (до счёта), `--write`, `--check` (ничего не пишет, реестр не читает — класс № 215).

python3 -W ignore -m models_v2.gl3v.kal.k3.report3 register | --write | --check
"""
from __future__ import annotations

import sys

import pandas as pd

from ...common import reestr
from .. import render, report, spec
from . import spec3, tables3

NOTE = "KAL3: калибровка простых версий по правилу (24), толкование (37), KAL/PROTOKOL_KAL3.md, Ж-313"


def register() -> int:
    """Регистрация 18 пар до счёта; отказ, если ряды этих моделей уже есть."""
    if any(p for c in spec3.CELLS3 for p in spec.KAL_DATA.glob(f"KAL.{c.model}.*.parquet")):
        raise SystemExit("ряды Р3-KAL3 уже есть: регистрация после счёта запрещена")
    spec3.alias_proof()
    for id_, h in spec3.reg_pairs3():
        reestr.register(id_, "KAL", "KAL", "full", spec3.code_sha3(), spec3.protocol3_sha(), NOTE, h=h)
    print(f"зарегистрировано пар: {len(spec3.reg_pairs3())}")
    return 0


def _registered() -> None:
    have = {(r["id"], r["h"]): r for r in reestr.read() if r["kind"] == "reg"}
    for id_, h in spec3.reg_pairs3():
        r = have.get((id_, str(h)))
        if r is None or r["params_sha"] != spec3.protocol3_sha() or r["code_sha"] != spec3.code_sha3():
            raise SystemExit(f"пара ({id_}, h={h}) не зарегистрирована или код/протокол изменены после регистрации")


def _pct(x) -> str:
    return "—" if x != x else f"{x:.2f}".replace(".", ",")


def _md(T: dict) -> str:
    sel, osn, dev = T["KAL3_SEL.csv"], T["KAL3_OSN.csv"], T["KAL3_DEV.csv"]
    v = render._v
    out = ["# Калибровка простых версий по правилу (24) (Р3-KAL3, толкование (37))", "",
           f"Статус: **исследовательский результат**; выбор КЛ — правилом (24) на строгом dev (t⁺ ≤ 31.12.2021) **на самом ряде**, full — годы 2017–2025. "
           f"Протокол `PROTOKOL_KAL3.md` sha {spec3.protocol3_sha()[:12]}, код `kal/k3` sha {spec3.files_sha3()[:12]}; шкала О, М17 = среднее по 17 бумагам. "
           "Строка «справочно (КЛ перенесена)» — прежняя спецификация с КЛ, заданной или унаследованной до (37), на тех же рядах.", "",
           "## 1. Выбор и М17 до и после", "",
           "| ряд | h | режим | вариант | М17 dev до | М17 dev после | М17 full до | М17 full после | D1 full до | D1 full после | снижение full, % |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, o in osn.iterrows():
        out.append(f"| `{o['series']}` | {o['h']} | {o['mode']} | {v(o['selected'])} | " + " | ".join(
            render._f(o[k]) for k in ("M17_dev_KL0", "M17_dev", "M17_full_KL0", "M17_full", "D1_full_KL0", "D1_full")) + f" | {_pct(o['rel_full'])} |")
    out += ["", "## 2. Совпал ли выбор по правилу с перенесённой КЛ", "", "| ряд | h | выбрано по правилу | перенесённая | совпало |", "|---|---|---|---|---|"]
    out += [f"| `{s['series']}` | {s['h']} | {v(s['selected'])} | {v(s['carried'])} | {'да' if s['same_as_carried'] else 'нет'} |" for _, s in sel.iterrows()]
    out += ["", f"`T1-C3B-HARC-F` — алиас `T1-C3-HARC-F` (sha256 файлов равны: `{spec3.alias_proof()[:16]}…`), нового счёта и регистрации нет; строка идёт из ячейки HAR-C h5.", "",
            "## 3. Правило выбора на строгом dev: все варианты", "",
            "| ряд | h | вариант | М17 dev КЛ0 | М17 dev | снижение, % | лет лучше из 5 | DM p | принят |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in dev.iterrows():
        out.append(f"| {r['model']} | {r['h']} | {v(r['variant'])}{' ✔' if r['selected'] else ''} | {render._f(r['M17_KL0'])} | {render._f(r['M17'])} | "
                   f"{_pct(r['rel_pct'])} | {r['years_better']} | {render._f(r['dm_p1'], 3)} | {'да' if r['accepted'] else 'нет'} |")
    out += ["", "Файлы: `KAL3_DEV.csv`, `KAL3_FULL.csv`, `KAL3_FULL_TICK.csv`, `KAL3_FULL_YEAR.csv`, `KAL3_C.csv` (оценённые c по годам и бумагам), `KAL3_SEL.csv`, `KAL3_OSN.csv`; "
            "ряды — `data/regen/gl3v/KAL/KAL.<XGBH|LGBU5|HARU5>.<вариант>.<окно>.h<h>.parquet`.", ""]
    return "\n".join(out)


def write() -> int:
    _registered()
    T, series = tables3.build()
    files = report.series_files(series)
    for name, df in T.items():
        (spec.KAL_DOC / name).write_text(render.csv_text(df), encoding="utf-8")
    (spec.KAL_DOC / "KAL3.md").write_text(_md(T), encoding="utf-8")
    for p, df in files.items():
        df.to_parquet(p, index=False)
    done = {(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "res"}
    dev = T["KAL3_DEV.csv"]
    for _, r in dev[dev["model"] != "HARC"].iterrows():
        key = (f"KAL.{r['model']}.{r['variant']}", str(r["h"]))
        if key not in done:
            reestr.record(key[0], float(r["M17"]), h=r["h"])
    print(f"таблиц {len(T) + 1}, рядов {len(files)}")
    return 0


def check() -> int:
    """Пересчёт из сохранённых рядов и сверка с файлами; реестр не читается, ничего не пишется."""
    T, series = tables3.build()
    bad = [n for n, df in T.items() if (spec.KAL_DOC / n).read_text(encoding="utf-8") != render.csv_text(df)]
    if (spec.KAL_DOC / "KAL3.md").read_text(encoding="utf-8") != _md(T):
        bad.append("KAL3.md")
    for p, df in report.series_files(series).items():
        if not p.exists() or not report._same(pd.read_parquet(p), df):
            bad.append(p.name)
    print("OK" if not bad else f"РАСХОЖДЕНИЕ: {bad[:10]}")
    return 0 if not bad else 1


def main(argv: list) -> int:
    cmds = {"register": register, "--write": write, "--check": check}
    if len(argv) != 1 or argv[0] not in cmds:
        print("использование: register | --write | --check", file=sys.stderr)
        return 2
    return cmds[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
