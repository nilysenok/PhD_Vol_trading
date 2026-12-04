"""Диагностика листа В4-H22R2 (LightGBM h22, второй набор гипотез). Одна команда; только dev (t⁺ ≤ 31.12.2021); обучений бустинга нет.

Запуск из корня копии:  python3 -W ignore docs/plany/lgbm/gipotezy_h22_r2/diag/diag_r2.py --write | --check
--write пишет csv рядом со скриптом; --check пересчитывает и сверяет с записанными (ничего не пишет). Любой другой аргумент — отказ без записи.
Отказ (SystemExit): путь входа с full / fwd / OTL / PROTOKOL_OTLOZH; строка с t⁺ > 31.12.2021; ряд с датой позже 30.11.2021; М17 dev баз ≠ записанным.
Все числа — «потолок / диагностика» (подбор и счёт на одном dev); кандидатом ни одна строка не является.
Таблицы: R0_meta, READ_FILES_R2, R1* (рыночная часть), R2 (гипотезы рыночной части), R3* (MON и ансамбль), R4 (ансамбли сохранённых рядов),
R5* (схема обучения), R6 (разложение ошибки S3), R7 (третий слой), R8 (календарь даты цели, стек якорей, сочетания), R9 (ансамбли против S4, контроль уровня).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r2_lib as L  # noqa: E402
import r2_dop  # noqa: E402
import r2_rynok  # noqa: E402
import r2_ryady  # noqa: E402
import r2_s4  # noqa: E402
import r2_skhema  # noqa: E402

M = L.M
HYP = ("R2", "R3_", "R4", "R5_", "R7", "R8", "R9")


def build() -> dict:
    D, C, P, X = L.frame()
    if D["tp"].max() > L.CUT or P["date"].max() > L.CUT or X.index.max() > L.CUT:
        raise SystemExit("отказ: дата позже 31.12.2021")
    m17 = lambda c: float(pd.Series(M.ql(D["rv"], D[c]), index=D.index).groupby(D["ticker"]).mean().mean())  # noqa: E731
    if abs(m17("f") - M.M17_F3_DEV) > 5e-7 or abs(m17("s3") - L.M17_S3_DEV) > 5e-7:
        raise SystemExit(f"М17 dev баз: F3 {m17('f'):.6f}, S3 {m17('s3'):.6f} ≠ записанным")
    out = {}
    out.update(r2_rynok.build(D, C, X))
    out.update(r2_ryady.build(D, C))
    out.update(r2_skhema.build(D, C, P, X))
    out.update(r2_dop.build(D, C, X))
    out.update(r2_s4.build(D, C, X))
    out["R0_meta.csv"] = pd.DataFrame([{"строк_dev": len(D), "бумаг": D["ticker"].nunique(), "дата_с": str(D["date"].min().date()), "дата_по": str(D["date"].max().date()),
                                        "max_t+": str(D["tp"].max().date()), "max_дата_панели": str(P["date"].max().date()), "M17_dev_F3": round(m17("f"), 6), "M17_dev_S3": round(m17("s3"), 6),
                                        "M17_dev_S4": round(m17("s4"), 6), "строк_в_таблицах_гипотез": int(sum(len(v) for k, v in out.items() if k.startswith(HYP)))}])
    rf = pd.DataFrame(M.READ).drop_duplicates().sort_values("file").reset_index(drop=True)
    if rf["file"].str.contains("full|fwd|OTL|PROTOKOL_OTLOZH").any():
        raise SystemExit("отказ: среди входов запрещённый файл")
    out["READ_FILES_R2.csv"] = rf
    return out


def main(a: list) -> int:
    if a not in (["--write"], ["--check"]):
        print("использование: diag_r2.py --write | --check (другие аргументы — отказ без записи)")
        return 2
    out = build()
    bad = L.compare(out, HERE, a == ["--write"])
    m = out["R0_meta.csv"].iloc[0]
    print(f"строк dev {m['строк_dev']}, max t⁺ {m['max_t+']}, max дата панели {m['max_дата_панели']}; входов {len(out['READ_FILES_R2.csv'])}; строк гипотез {m['строк_в_таблицах_гипотез']}")
    print(f"М17 dev F3 {m['M17_dev_F3']:.6f}, S3 {m['M17_dev_S3']:.6f}")
    if a == ["--check"]:
        print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    print("write: OK, файлов", len(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
