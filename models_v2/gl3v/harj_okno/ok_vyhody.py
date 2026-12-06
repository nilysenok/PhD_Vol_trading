"""HARJ-OKNO: выходы (`docs/plany/harj/OKNO/`, ряды — `data/regen/gl3v/HARJ/OKNO/`) и сверка. `out()` — счёт всех окон и запись; `check()` — пересчёт в памяти и сверка с файлами БЕЗ записи (код 1 при расхождении).
Контроль: OK.W55 побитно равен рядам K11.Jl15 (full и тест 2019 × h1, h5, h22); М17 базовой — шесть контрольных чисел задания до 6 знаков."""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_gl3 import g3_konst as K
from models_v2.gl3v.harj_pod import pd_spec as P

from . import ok_dm as DM, ok_metriki as MK, ok_ohrana as OH, ok_otchet as OT, ok_raschet as RS, ok_spec as S

CSV = {"OKNO_M17.csv": "m17", "OKNO_GODA.csv": "goda", "OKNO_TIKERY.csv": "tikery", "OKNO_T2019.csv": "t2019", "OKNO_DM.csv": "dm", "OKNO_PARY_ZAMENY.csv": "pary"}
TOL = 1e-12


def tables(R: dict) -> dict:
    return {"m17": MK.m17_table(R), "goda": MK.goda_table(R), "tikery": MK.tickers_table(R), "t2019": MK.test_table(R), "dm": DM.dm_table(R), "pary": MK.pary_zameny_table(R)}


def csv_text(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return S.STATUS + "\n" + buf.getvalue()


def read_csv_file(name: str) -> pd.DataFrame:
    return pd.read_csv(S.DOCS / name, comment="#")


def same_frame(a: pd.DataFrame, b: pd.DataFrame, bitwise: bool) -> bool:
    """Кадры равны: те же столбцы и ключи; числа — побитно или относительно до 1e-12."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if x.dtype.kind == "f":
            ok = np.array_equal(x, y, equal_nan=True) if bitwise else bool(np.all(np.isclose(x, y, rtol=TOL, atol=0, equal_nan=True)))
        else:
            ok = bool(np.array_equal(x, y))
        if not ok:
            return False
    return True


def kontrol_k11(R: dict) -> dict:
    """{'full.h1': bool, …, 'test.h22': bool}: OK.W55 побитно равен рядам K11.Jl15 из `POD/K11` (все столбцы)."""
    res = {}
    for h in S.HORIZONS:
        ref = {"full": pd.read_parquet(P.out(11) / f"K11.Jl15.h{h}.full.parquet"), "test": pd.read_parquet(P.out(11) / f"K11.Jl15.T2019_h{h}.parquet")}
        for k in ("full", "test"):
            res[f"{k}.h{h}"] = same_frame(R[S.BASE][k][h][list(ref[k].columns)].reset_index(drop=True), ref[k], True)
    return res


def kontrol_chisla(M: pd.DataFrame, T: pd.DataFrame) -> list:
    """Шесть контрольных чисел задания (К11.Jl15, до 6 знаков): M17 А и тест 2019 у OK.W55."""
    bad = []
    for h in S.HORIZONS:
        a = round(OT.pick(M, "m17", okno=S.BASE, h=h, period="A"), 6)
        b = round(OT.pick(T, "m17_test2019", okno=S.BASE, h=h), 6)
        bad += [f"М17 А h{h}: {a} ≠ {K.CONTROL_FULL[h]}"] * (a != K.CONTROL_FULL[h]) + [f"тест 2019 h{h}: {b} ≠ {K.CONTROL_TEST[h]}"] * (b != K.CONTROL_TEST[h])
    return bad


def schet(R: dict) -> dict:
    """SCHET_OKNO.json: справочные просмотры окон (не отбор); база K11.Jl15 повторяет уже учтённые пары."""
    n = len(S.IDS) * len(S.HORIZONS)
    shas = {p.name: S.sha_file(p) for p in sorted(S.OUT.glob("*"))}
    return {"статус": "справочный счёт по карточке OKNO/KARTOCHKA.md; не отбор; счётчики POD/SCHET.json не растут", "окон": len(S.IDS), "горизонтов": len(S.HORIZONS),
            "просмотров_full": n, "из_них_повтор_базовой_K11.Jl15": len(S.HORIZONS), "новых_просмотров_full": n - len(S.HORIZONS),
            "просмотров_тест2019": n, "из_них_повтор_базовой_тест2019": len(S.HORIZONS), "новых_просмотров_тест2019": n - len(S.HORIZONS), "якорь_2026_прогонов": n, "порог_пар": S.N_MIN_OKNO,
            "pod_schet_sha256_на_момент_счёта": S.sha_file(S.POD_SCHET), "код_sha256": S.code_sha(), "ряды_sha256": shas}


def write_all(R: dict, T: dict, ctrl: dict) -> None:
    S.DOCS.mkdir(parents=True, exist_ok=True)
    for name, key in CSV.items():
        (S.DOCS / name).write_text(csv_text(T[key]), encoding="utf-8")
    (S.DOCS / "OKNO.md").write_text(OT.build(T, ctrl), encoding="utf-8")
    (S.DOCS / "SCHET_OKNO.json").write_text(json.dumps(schet(R), ensure_ascii=False, indent=1), encoding="utf-8")


def out() -> int:
    OH.start()
    with OH.patches():
        pf, pe = RS.panels()
        R = RS.all_series(pf, pe)
    ctrl = kontrol_k11(R)
    if not all(ctrl.values()):
        print("OK.W55 не равен K11.Jl15 побитно:", [k for k, v in ctrl.items() if not v])
        return 1
    RS.write_series(R)
    T = tables(R)
    bad = kontrol_chisla(T["m17"], T["t2019"])
    if bad:
        print("\n".join(bad))
        return 1
    write_all(R, T, {"k11": sum(ctrl.values())})
    print(f"записано: {len(S.IDS) * 9} рядов, {len(CSV)} csv, OKNO.md, SCHET_OKNO.json; контроль K11.Jl15 побитно {sum(ctrl.values())} из 6")
    return 0


def check_series(R: dict, D: dict) -> list:
    """Пересчёт `R` равен рядам на диске `D` (до 1e-12 относительно)."""
    return [f"{w} {k} h{h}: ряд на диске ≠ пересчёту" for w in S.IDS for k in ("full", "y2026", "test") for h in S.HORIZONS if not same_frame(R[w][k][h], D[w][k][h], False)]


def check_files(R: dict, T: dict, ctrl: dict) -> list:
    bad = [f"{n}: не равен пересборке" for n, k in CSV.items() if not same_frame(read_csv_file(n), pd.read_csv(io.StringIO(csv_text(T[k])), comment="#"), False)]
    if (S.DOCS / "OKNO.md").read_text(encoding="utf-8") != OT.build(T, ctrl):
        bad.append("OKNO.md: текст не равен пересборке")
    js, now = json.loads((S.DOCS / "SCHET_OKNO.json").read_text(encoding="utf-8")), schet(R)
    bad += [f"SCHET_OKNO.json: {k} не равен пересчёту" for k in now if k != "pod_schet_sha256_на_момент_счёта" and js.get(k) != now[k]]
    return bad


def check() -> int:
    OH.start()
    with OH.patches():
        pf, pe = RS.panels()
        R, D = RS.all_series(pf, pe), RS.read_series()
        ctrl = kontrol_k11(R)
    T = tables(R)
    bad = check_series(R, D) + [f"контроль K11.Jl15: {k} не побитно" for k, v in ctrl.items() if not v] + kontrol_chisla(T["m17"], T["t2019"]) + check_files(R, T, {"k11": sum(ctrl.values())})
    OH.stop()
    rep, late = OH.report(), OH.scan_outputs()
    bad += [f"запрещённый путь открыт: {p}" for p in rep["forbidden"]] + [f"{f}: даты позже 03.02.2026 {v}" for f, v in late.items()]
    w = [i for i, ln in enumerate((S.DOCS / "OKNO.md").read_text(encoding="utf-8").split("\n")) if ln.startswith("|") and len(ln) > OT.WIDTH]
    bad += [f"OKNO.md: строка таблицы шире {OT.WIDTH} знаков (№ {i + 1})" for i in w]
    print(f"G2 побитно: full h1 h5 h22 и тест 2019 h1 h5 h22 — {'ok' if all(ctrl.values()) else 'НЕТ'} ({sum(ctrl.values())} из 6)")
    print(f"G5 открыто файлов {rep['n_opened']}, запрещённых {rep['n_forbidden']} (хук аудита open + обёртка pandas); даты выходов ≤ 03.02.2026: {'ok' if not late else 'НЕТ'}")
    sha = json.loads((S.DOCS / "SCHET_OKNO.json").read_text(encoding="utf-8"))["pod_schet_sha256_на_момент_счёта"]
    print(f"G7 POD/SCHET.json sha256 {S.sha_file(S.POD_SCHET)} ({'как на момент счёта окон' if S.sha_file(S.POD_SCHET) == sha else 'ОТЛИЧАЕТСЯ от момента счёта окон'})")
    print("\n".join(bad) if bad else "HARJ OKNO: ряды, таблицы, OKNO.md, SCHET_OKNO.json, контроль K11.Jl15 совпадают с пересборкой: ok")
    return 1 if bad else 0
