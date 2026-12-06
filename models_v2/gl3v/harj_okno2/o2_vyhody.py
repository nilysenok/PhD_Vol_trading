"""HARJ-OKNO2: выходы (`docs/plany/harj/OKNO2/`, ряды — `data/regen/gl3v/HARJ/OKNO2/`) и сверка. `out()` — счёт семи окон и запись (отказ, если карточка не закоммичена в HEAD); `check()` — пересчёт в памяти и сверка с файлами БЕЗ записи.
Контроль: ряды O2.W62 побитно равны рядам базовой K14 (full и тест 2019 × h1, h5, h22), sha рядов — из `CENTR/K14/STUPENI.csv`."""
from __future__ import annotations

import io
import json
import subprocess

import pandas as pd

from models_v2.gl3v.harj_centr import ct_dvizhok as CD
from models_v2.gl3v.harj_okno import ok_ohrana as OH
from models_v2.gl3v.harj_okno.ok_vyhody import same_frame

from . import o2_dm as DM, o2_metriki as MT, o2_otchet as OT, o2_raschet as RS, o2_spec as S

CSV = {"OKNO2_M17.csv": "m17", "OKNO2_GODA.csv": "goda", "OKNO2_TIKERY.csv": "tikery", "OKNO2_T2019.csv": "t2019", "OKNO2_DM.csv": "dm", "OKNO2_PARY_ZAMENY.csv": "pary", "OKNO2_RAS.csv": "ras"}
CARD = "docs/plany/harj/OKNO2/KARTOCHKA.md"


def card_committed() -> str:
    """'' — карточка закоммичена в HEAD без изменений; иначе причина отказа."""
    git = lambda *a: subprocess.run(["git", "-C", str(S.ROOT), *a], capture_output=True, text=True)  # noqa: E731
    if not git("log", "--oneline", "-1", "--", CARD).stdout.strip():
        return f"{CARD} не закоммичена в HEAD"
    if git("status", "--porcelain", "--", CARD).stdout.strip():
        return f"{CARD} изменена после коммита"
    return ""


def tables(R: dict) -> dict:
    T = MT.tables(R)
    T["dm"] = DM.dm_table(R)
    return T


def csv_text(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return S.STATUS + "\n" + buf.getvalue()


def read_csv_file(name: str) -> pd.DataFrame:
    return pd.read_csv(S.DOCS / name, comment="#")


def kontrol_baza(R: dict) -> dict:
    """{'full.h1': bool, …}: O2.W62 побитно равен рядам базовой на диске (`CENTR/K14`, все столбцы) и sha ряда равна записанной в `STUPENI.csv`."""
    st = pd.read_csv(S.K14 / "STUPENI.csv")
    st = st[st["id"] == S.BASE_CELL].iloc[0]
    res = {}
    for h in S.HORIZONS:
        ref = {"full": pd.read_parquet(S.K14_OUT / f"{S.BASE_CELL}.h{h}.full.parquet"), "test": pd.read_parquet(S.K14_OUT / f"{S.BASE_CELL}.T2019_h{h}.parquet")}
        sha = {"full": st[f"sha_full_h{h}"], "test": st[f"sha_test2019_h{h}"]}
        for k in ("full", "test"):
            fr = R[S.BASE][k][h]
            res[f"{k}.h{h}"] = same_frame(fr[list(ref[k].columns)].reset_index(drop=True), ref[k], True) and CD.series_sha(fr) == sha[k]
    return res


def schet(R: dict) -> dict:
    """SCHET_OKNO.json: справочные просмотры окон (не отбор); окно 62 месяца повторяет уже учтённую базовую."""
    n = len(S.IDS) * len(S.HORIZONS)
    return {"статус": "справочный счёт по карточке OKNO2/KARTOCHKA.md; не отбор; счётчики CENTR/SCHET.json не растут", "окон": len(S.IDS), "горизонтов": len(S.HORIZONS),
            "просмотров_full": n, "из_них_повтор_базовой_K14": len(S.HORIZONS), "новых_просмотров_full": n - len(S.HORIZONS), "просмотров_тест2019": n, "из_них_повтор_базовой_тест2019": len(S.HORIZONS),
            "новых_просмотров_тест2019": n - len(S.HORIZONS), "якорь_2026_прогонов": n, "порог_пар": S.N_MIN_OKNO, "centr_schet_sha256_на_момент_счёта": S.sha_file(S.CENTR_SCHET), "код_sha256": S.code_sha(),
            "ряды_sha256": {p.name: S.sha_file(p) for p in sorted(S.OUT.glob("*"))}}


def write_all(R: dict, T: dict, ctrl: dict) -> None:
    S.DOCS.mkdir(parents=True, exist_ok=True)
    for name, key in CSV.items():
        (S.DOCS / name).write_text(csv_text(T[key]), encoding="utf-8")
    (S.DOCS / "OKNO2.md").write_text(OT.build(T, ctrl), encoding="utf-8")
    (S.DOCS / "SCHET_OKNO.json").write_text(json.dumps(schet(R), ensure_ascii=False, indent=1), encoding="utf-8")


def out() -> int:
    why = card_committed()
    if why:
        print(f"отказ: {why}")
        return 1
    OH.start()
    with OH.patches():
        pf, pe = RS.panels()
        R = RS.all_series(pf, pe)
    OH.stop()
    ctrl = kontrol_baza(R)
    if not all(ctrl.values()):
        print("O2.W62 не равен базовой K14 побитно:", [k for k, v in ctrl.items() if not v])
        return 1
    RS.write_series(R)
    write_all(R, tables(R), {"baza": sum(ctrl.values())})
    print(f"записано: {len(S.IDS) * 9} рядов, {len(CSV)} csv, OKNO2.md, SCHET_OKNO.json; контроль O2.W62 = K14 побитно {sum(ctrl.values())} из 6")
    return 0


def check_series(R: dict, D: dict) -> list:
    """Пересчёт `R` равен рядам на диске `D` (до 1e-12 относительно)."""
    return [f"{w} {k} h{h}: ряд на диске ≠ пересчёту" for w in S.IDS for k in ("full", "y2026", "test") for h in S.HORIZONS if not same_frame(R[w][k][h], D[w][k][h], False)]


def check_files(R: dict, T: dict, ctrl: dict) -> list:
    bad = [f"{n}: не равен пересборке" for n, k in CSV.items() if not same_frame(read_csv_file(n), pd.read_csv(io.StringIO(csv_text(T[k])), comment="#"), False)]
    if (S.DOCS / "OKNO2.md").read_text(encoding="utf-8") != OT.build(T, ctrl):
        bad.append("OKNO2.md: текст не равен пересборке")
    js, now = json.loads((S.DOCS / "SCHET_OKNO.json").read_text(encoding="utf-8")), schet(R)
    return bad + [f"SCHET_OKNO.json: {k} не равен пересчёту" for k in now if k != "centr_schet_sha256_на_момент_счёта" and js.get(k) != now[k]]


def check() -> int:
    OH.start()
    with OH.patches():
        pf, pe = RS.panels()
        R, D = RS.all_series(pf, pe), RS.read_series()
    OH.stop()
    ctrl = kontrol_baza(R)
    T = tables(R)
    bad = check_series(R, D) + [f"контроль K14: {k} не побитно" for k, v in ctrl.items() if not v] + check_files(R, T, {"baza": sum(ctrl.values())})
    rep, late = OH.report(), scan_outputs()
    bad += [f"запрещённый путь открыт: {p}" for p in rep["forbidden"]] + [f"{f}: даты позже 03.02.2026 {v}" for f, v in late.items()]
    wide = [i + 1 for i, ln in enumerate((S.DOCS / "OKNO2.md").read_text(encoding="utf-8").split("\n")) if ln.startswith("|") and len(ln) > OT.TB.WIDTH]
    bad += [f"OKNO2.md: строка таблицы шире {OT.TB.WIDTH} знаков (№ {i})" for i in wide]
    print(f"G2 побитно: full h1 h5 h22 и тест 2019 h1 h5 h22 — {'ok' if all(ctrl.values()) else 'НЕТ'} ({sum(ctrl.values())} из 6)")
    print(f"G7 открыто файлов {rep['n_opened']}, запрещённых {rep['n_forbidden']} (хук аудита open + обёртка pandas); даты выходов ≤ 03.02.2026: {'ok' if not late else 'НЕТ'}")
    sha = json.loads((S.DOCS / "SCHET_OKNO.json").read_text(encoding="utf-8"))["centr_schet_sha256_на_момент_счёта"]
    print(f"G8 CENTR/SCHET.json sha256 {S.sha_file(S.CENTR_SCHET)} ({'как на момент счёта окон' if S.sha_file(S.CENTR_SCHET) == sha else 'ОТЛИЧАЕТСЯ от момента счёта окон'})")
    print("\n".join(bad) if bad else "HARJ OKNO2: ряды, таблицы, OKNO2.md, SCHET_OKNO.json, контроль K14 совпадают с пересборкой: ok")
    return 1 if bad else 0


def scan_outputs() -> dict:
    """{файл: даты позже 03.02.2026}: тексты выходов и столбцы дат рядов; пусто — ok."""
    bad = {}
    for p in sorted(S.DOCS.glob("OKNO2*")) + sorted(S.DOCS.glob("SCHET_OKNO.json")):
        late = OH.late_dates(p.read_text(encoding="utf-8"))
        if late:
            bad[p.name] = late
    for p in sorted(S.OUT.glob("*.parquet")):
        d = pd.read_parquet(p, columns=["date", "tp"])
        late = [c for c in ("date", "tp") if pd.to_datetime(d[c]).max() > S.LIMIT]
        if late:
            bad[p.name] = late
    return bad
