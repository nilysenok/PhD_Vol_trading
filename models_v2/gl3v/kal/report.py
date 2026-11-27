"""Генератор калибровки: `register` (до счёта), `--write`, `--check` (ничего не пишет, реестр не читает — класс № 215).

python3 -W ignore -m models_v2.gl3v.kal.report register | --write | --check
"""
from __future__ import annotations

import sys

import pandas as pd

from ..common import reestr
from . import render, spec, tables

NOTE = "KAL: калибровка уровня, протокол KAL/PROTOKOL_KAL.md, Ж-313 п. 1"


def series_files(series: dict) -> dict:
    """{путь: кадр} для калиброванных рядов: окна full и dev (строго t⁺ ≤ 31.12.2021); столбцы f_s<i>, c_s<i> по зёрнам."""
    from ..common import m17_extra
    out = {}
    for (model, h, v), frames in series.items():
        if v == "KL0":
            continue
        base = frames[0][["date", "ticker", "rv", "tp"]].copy()
        for i, d in enumerate(frames):
            base[f"f_s{i}"], base[f"c_s{i}"] = d["f"].to_numpy(), d["c"].to_numpy()
        wins = (("dev", base[pd.MultiIndex.from_frame(base[["date", "ticker"]]).isin(m17_extra.strict_keys(h))]),)
        for w, df in (wins if model in spec.DEV_ONLY else (("full", base),) + wins):
            out[spec.KAL_DATA / f"KAL.{model}.{v}.{w}.h{h}.parquet"] = df.reset_index(drop=True)
    return out


NOTE2 = "KAL2: КЛ6b и гибрид h22 после просмотра КЛ6, отступление от предрегистрации, KAL/PROTOKOL_KAL2.md, толкования (30), (31)"
CORE = ("pit.py", "spec.py", "calc.py", "evalu.py")  # файлы, меняющие числа: их sha — в регистрации KAL2


def register() -> int:
    """Регистрация пар КЛ6b и гибрида h22 до их счёта; отказ, если их ряды уже есть. Прежние 120 пар регистрировались до счёта по `PROTOKOL_KAL.md`."""
    if any(spec.KAL_DATA.glob("KAL.*.KL6b.*.parquet")) or any(spec.KAL_DATA.glob("KAL.HYB.*.parquet")):
        raise SystemExit("ряды КЛ6b или гибрида уже есть: регистрация после счёта запрещена")
    for id_, h in spec.reg_pairs_v2():
        reestr.register(id_, "KAL", "KAL", "full", spec.files_sha(CORE), spec.protocol2_sha(), NOTE2, h=h)
    print(f"зарегистрировано пар: {len(spec.reg_pairs_v2())}")
    return 0


def _registered() -> None:
    """Прежние пары — с sha `PROTOKOL_KAL.md` (код тогда был другой, число КЛ1–КЛ6 проверяет побитная сверка рядов); новые — с sha кода CORE и `PROTOKOL_KAL2.md`."""
    have = {(r["id"], r["h"]): r for r in reestr.read() if r["kind"] == "reg"}
    for pairs, code, proto in ((spec.reg_pairs_v1(), None, spec.protocol_sha()), (spec.reg_pairs_v2(), spec.files_sha(CORE), spec.protocol2_sha())):
        for id_, h in pairs:
            r = have.get((id_, str(h)))
            if r is None or r["params_sha"] != proto or (code is not None and r["code_sha"] != code):
                raise SystemExit(f"пара ({id_}, h={h}) не зарегистрирована или код/протокол изменены после регистрации")


def write() -> int:
    _registered()
    T, series = tables.build()
    files = series_files(series)
    meta = render.code_meta()
    spec.KAL_DOC.mkdir(parents=True, exist_ok=True)
    spec.KAL_DATA.mkdir(parents=True, exist_ok=True)
    for name, df in T.items():
        (spec.KAL_DOC / name).write_text(render.csv_text(df), encoding="utf-8")
    (spec.KAL_DOC / "KAL.md").write_text(render.render(T, meta), encoding="utf-8")
    for p, df in files.items():
        df.to_parquet(p, index=False)
    done = {(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "res"}
    dev = T["KAL_DEV.csv"]
    for _, r in dev.iterrows():
        key = (f"KAL.{r['model']}.{r['variant']}", str(r["h"]))
        if key not in done:
            reestr.record(key[0], float(r["M17"]), h=r["h"])
    print(f"таблиц {len(T) + 1}, рядов {len(files)}, результатов в реестр: {len(dev)}")
    return 0


def check() -> int:
    """Пересчёт из сохранённых рядов и сверка с файлами; реестр не читается, ничего не пишется."""
    T, series = tables.build()
    bad = [n for n, df in T.items() if (spec.KAL_DOC / n).read_text(encoding="utf-8") != render.csv_text(df)]
    if (spec.KAL_DOC / "KAL.md").read_text(encoding="utf-8") != render.render(T, render.code_meta()):
        bad.append("KAL.md")
    for p, df in series_files(series).items():
        if not p.exists() or not _same(pd.read_parquet(p), df):
            bad.append(p.name)
    print("OK" if not bad else f"РАСХОЖДЕНИЕ: {bad[:10]}")
    return 0 if not bad else 1


def _same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return a.shape == b.shape and all((a[c].to_numpy() == b[c].to_numpy()).all() for c in a.columns)


def main(argv: list) -> int:
    cmds = {"register": register, "--write": write, "--check": check}
    if len(argv) != 1 or argv[0] not in cmds:
        print("использование: register | --write | --check", file=sys.stderr)
        return 2
    return cmds[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
