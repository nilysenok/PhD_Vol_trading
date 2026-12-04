"""Лист H22: запуск. `--write` пишет csv и USTOJCHIVOST_H22.md в docs/plany/xgb/h22/; `--check` пересобирает и сверяет с файлами, ничего не пишет (rc 0 — совпало).

OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.xgbfix.h22_run --write | --check
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

from . import h22_data as D
from . import h22_bootchk, h22_dates, h22_doc, h22_doc2, h22_krug2, h22_sverka, h22_tables as T
from . import spec_series as SS

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/plany/xgb/h22"
MD = "USTOJCHIVOST_H22.md"
CODE = sorted(Path(__file__).parent.glob("h22_*.py"))


def csv_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format="%.12g", lineterminator="\n")


def vhody() -> pd.DataFrame:
    """sha256 файлов рядов версий (те, что есть в копии) и файлов кода листа."""
    rows = []
    for key, (sid, kl) in D.VERSIONS.items():
        sha = D.sha_inputs(key)
        rows += [{"kind": "ряд", "version": sid, "path": p, "sha256": s} for p, s in sorted(sha.items())]
        if not sha:
            rows.append({"kind": "ряда нет", "version": sid, "path": "", "sha256": ""})
    for kind, name, p in (("ряд", h22_krug2.SPEC_B, SS.ms.WF / f"xgboost_h{D.H}_annual.parquet"), ("панель", "features_all (цель, дата цели)", SS.FEATURES)):  # входы круга 2
        rows.append({"kind": kind if p.exists() else "ряда нет", "version": name, "path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""})
    rows += [{"kind": "код", "version": "xgbfix", "path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in CODE]
    return pd.DataFrame(rows)


def build_all() -> dict:
    """Все csv листа: имя -> DataFrame (бутстрап детерминирован: seed 2811)."""
    ctx = T.collect()
    t2, t2s = T.p2(ctx)
    t3, t3w = T.p3(ctx)
    t4, t5 = T.p4(ctx), T.p5(ctx)
    return {"P1_TOCHKA": T.p1(ctx), "P2_BEZ_BUMAGI": t2, "P2_SVODKA": t2s, "P3_PO_GODAM": t3, "P3_BEZ_GODA": t3w, "P4_BUTSTRAP": t4, "P5_ZERNA": t5,
            "P6_PO_BUMAGAM": T.p6(ctx), "SVERKA": h22_sverka.build(ctx), "VERDIKT": T.verdict(ctx, t4, t5, t2s),
            **h22_dates.build(ctx["L6"]["osn"], ctx["frame0"]), "P4_SVERKA_BOOT": h22_bootchk.compare(ctx["L6"]["osn"]), **h22_krug2.build(ctx), "VHODY": vhody()}


def write() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in build_all().items():
        (OUT / f"{name}.csv").write_text(csv_text(df), encoding="utf-8")
    (OUT / MD).write_text(h22_doc2.build(h22_doc.load(OUT)), encoding="utf-8")


def check() -> list:
    """Расхождения пересборки с файлами (пустой список — совпало). Файлов не пишет."""
    bad = []
    for name, df in build_all().items():
        p = OUT / f"{name}.csv"
        if not p.exists() or p.read_text(encoding="utf-8") != csv_text(df):
            bad.append(f"{name}.csv не совпал с пересборкой")
    md = OUT / MD
    if all((OUT / f"{n}.csv").exists() for n in h22_doc.CSV) and (not md.exists() or md.read_text(encoding="utf-8") != h22_doc2.build(h22_doc.load(OUT))):
        bad.append(f"{MD} не совпал со сборкой из csv")
    return bad


def main(argv: list) -> int:
    if argv == ["--write"]:
        write()
        print("записано:", OUT)
        return 0
    if argv == ["--check"]:
        bad = check()
        print("\n".join(bad) if bad else "ПРОВЕРКА ПРОЙДЕНА: csv и md совпали с пересборкой")
        return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
