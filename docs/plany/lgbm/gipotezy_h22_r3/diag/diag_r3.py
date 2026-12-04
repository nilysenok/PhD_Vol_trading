"""Диагностика листа В6-H22R3 (LightGBM h22, третий набор: дивидендный сигнал и календарь событий на дату цели). Одна команда; только dev; обучений бустинга нет.

Запуск из корня копии:  python3 -W ignore docs/plany/lgbm/gipotezy_h22_r3/diag/diag_r3.py --write | --check
--write пишет csv рядом со скриптом; --check пересчитывает и сверяет с записанными (ничего не пишет). Любой другой аргумент — отказ без записи.
Отказ (SystemExit): путь входа с full / fwd / OTL / PROTOKOL_OTLOZH или из запрещённых каталогов листа; строка с t⁺ > 31.12.2021; событие с датой гэпа > 31.12.2021;
ряд с датой позже 30.11.2021; М17 dev баз ≠ записанным; слой K1 над F3 ≠ известному ответу листа Р8-K1.
Все числа — «потолок / диагностика» (варианты просмотрены на одном dev); кандидатом ни одна строка не является.
Таблицы: E0_meta, READ_FILES_R3, E1 (данные дивидендов), E2 (доля потери у дня гэпа), E3 (поправки дня гэпа и контроли), E4 (ряды событий: источник и PIT-статус),
E5 (доля потери и снимаемая часть по категориям событий), E6 (сочетания и контроли событий), E7 (оракулы типа даты), E8 (итог: PIT-сочетания к S4 и к ансамблю).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r3_lib as R  # noqa: E402
import r3_cal  # noqa: E402
import r3_div  # noqa: E402
import r3_or  # noqa: E402

M = R.M
HYP = ("E3", "E5", "E6", "E7", "E8")
BAN_DIRS = ("docs/plany/lgbm/vorota", "docs/plany/lgbm/itog", "ZHURNAL", "gl3v_lgbm/h22f", "gl3v_lgbm/h22g", "gl3v_lgbm/h1f", ".env")


def build() -> dict:
    D, C, P, X, cl = R.frame()
    if D["tp"].max() > R.CUT or P["date"].max() > R.CUT or X.index.max() > R.CUT or cl["date"].max() > R.CUT:
        raise SystemExit("отказ: дата позже 31.12.2021")
    cal = np.unique(P["date"].to_numpy("datetime64[ns]"))
    ev = R.events(cal)
    gs = R.g2(D, ev[ev["strict"] == 1], cl)
    m = {"F3": R.m17(D, D["f"]), "S3": R.m17(D, D["s3"]), "S4": R.m17(D, D["s4"]), "ENS": R.m17(D, D["ens"]), "K1F3": R.m17(D, D["f"].to_numpy() + gs)}
    if abs(m["F3"] - M.M17_F3_DEV) > 5e-7 or abs(m["S4"] - R.M17_S4) > 5e-7 or abs(m["ENS"] - R.M17_ENS) > 5e-7:
        raise SystemExit(f"М17 dev баз ≠ записанным: {m}")
    if abs(m["K1F3"] - R.M17_K1F3) > 5e-6:
        raise SystemExit(f"K1 над F3: {m['K1F3']:.6f} ≠ известному ответу {R.M17_K1F3}")
    ref = pd.read_parquet(M.src(R.K1_REF), columns=["date", "ticker", "g2"])
    ref["date"] = pd.to_datetime(ref["date"])
    if ref["date"].max() > pd.Timestamp("2021-11-30"):
        raise SystemExit("отказ: ряд сверки K1 позже 30.11.2021")
    gr = D[["date", "ticker"]].merge(ref, on=["date", "ticker"], how="left")["g2"].to_numpy()
    out = {}
    out.update(r3_div.build(D, C, P, X, ev, cal, cl))
    o2, Z, sh_all = r3_cal.build(D, C, P, X, ev, gs)
    out.update(o2)
    out.update(r3_or.build(D, C, Z, r3_div.masks(D, ev, cal, cl), gs, sh_all))
    out["E0_meta.csv"] = pd.DataFrame([{"строк_dev": len(D), "бумаг": D["ticker"].nunique(), "дата_с": str(D["date"].min().date()), "дата_по": str(D["date"].max().date()),
                                        "max_t+": str(D["tp"].max().date()), "max_дата_панели": str(P["date"].max().date()), "max_дата_гэпа": str(ev["gap"].max().date()),
                                        "M17_dev_F3": round(m["F3"], 6), "M17_dev_S3": round(m["S3"], 6), "M17_dev_S4": round(m["S4"], 6), "M17_dev_ENS": round(m["ENS"], 6),
                                        "M17_dev_K1_над_F3": round(m["K1F3"], 6), "строк_g2>0_свой_расчёт": int((gs > 0).sum()), "строк_g2>0_ряд_Р8-K1": int((gr > 0).sum()),
                                        "строки_гэпа_совпали": int(((gs > 0) == (gr > 0)).all()), "max|Δg2|_к_ряду_Р8-K1": float(np.abs(gs - gr).max()),
                                        "строк_в_таблицах_гипотез": int(sum(len(v) for k, v in out.items() if k.startswith(HYP)))}])
    rf = pd.DataFrame(M.READ).drop_duplicates().sort_values("file").reset_index(drop=True)
    if rf["file"].str.contains("full|fwd|OTL|PROTOKOL_OTLOZH").any() or any(rf["file"].str.contains(b, regex=False).any() for b in BAN_DIRS):
        raise SystemExit("отказ: среди входов запрещённый файл")
    out["READ_FILES_R3.csv"] = rf
    return out


def main(a: list) -> int:
    if a not in (["--write"], ["--check"]):
        print("использование: diag_r3.py --write | --check (другие аргументы — отказ без записи)")
        return 2
    out = build()
    bad = R.compare(out, HERE, a == ["--write"])
    m = out["E0_meta.csv"].iloc[0]
    print(f"строк dev {m['строк_dev']}, max t⁺ {m['max_t+']}, max дата панели {m['max_дата_панели']}, max дата гэпа {m['max_дата_гэпа']}; входов {len(out['READ_FILES_R3.csv'])}; строк гипотез {m['строк_в_таблицах_гипотез']}")
    print(f"М17 dev F3 {m['M17_dev_F3']:.6f}, S4 {m['M17_dev_S4']:.6f}, ENS {m['M17_dev_ENS']:.6f}; K1 над F3 {m['M17_dev_K1_над_F3']:.5f}")
    if a == ["--check"]:
        print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    print("write: OK, файлов", len(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
