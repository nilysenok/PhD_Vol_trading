"""Таблица «было»: действующие версии LightGBM и новая HAR-J в двух чтениях из уже сохранённых рядов (лист В25-CHTENIE). Обучений нет.

Чтение рядов — только с предикатом `date < 2026-02-04` и проверкой sha256 (версии сессии — по `VERSII.csv`; HAR-J — по `ZAPISKA_CHATAM.md`).
Тест 2019: «из full» — строки 2019 года ряда full; «отд. прогон» — записанные числа `ITOG_2019.csv` (строки D) и `T19.csv` (вариант б h1);
для HAR-J — ряды `_T2019_` (отдельный прогон). Отдельный прогон LightGBM здесь не пересчитывается (рядов `H5-7.SREZ` теста 2019 на диске нет).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd

from . import chtenie

REPO = Path(__file__).resolve().parents[3]
HARJ = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj")
ZAPISKA = HARJ / "docs/plany/harj/ITOG2/ZAPISKA_CHATAM.md"
RYADY = HARJ / "docs/plany/harj/ITOG2/ryady"
HJ_PREFIX = "HARJ_K14.L6250.J5-6-8-10-12.W62.U125"
VERSII = REPO / "docs/plany/lgbm/itog/VERSII.csv"
BAG_DIR = "data/regen/gl3v_lgbm/h22bag/vorota"
SEEDS = tuple(f"G_s{s}" for s in (42, 43, 44))
# (id, h, путь относительно корня, столбец цели, столбцы прогноза, роль)
LGBM = [
    ("H1-5.OBA", 1, None, "tp", ("f",), "итоговая h1"),
    ("H5-7.SREZ", 5, None, "tp", SEEDS, "итоговая h5"),
    ("H22-11.ENS.K", 22, None, "tpan", ("f",), "h22 без сигнала"),
    ("H22-18.ENSK1.K", 22, None, "tpan", ("f",), "h22 с сигналом"),
    ("H22-60.BAG", 22, f"{BAG_DIR}/H22-60.BAG.full.h22.parquet", "tpan", ("f",), "справочно"),
    ("H22-60.BAGK1", 22, f"{BAG_DIR}/H22-60.BAGK1.full.h22.parquet", "tpan", ("f",), "справочно"),
]
GATES = {("H1-5.OBA", "full", "A"): 0.360250, ("H5-7.SREZ", "full", "A"): 0.620229,
         ("H22-11.ENS.K", "full", "A"): 0.863762, ("H22-18.ENSK1.K", "full", "A"): 0.839556}
HARJ_KNOWN = {(1, "full", "A"): 0.482459, (5, "full", "A"): 0.729579, (22, "full", "A"): 0.901400,
              (1, "full", "B"): 0.482583, (5, "full", "B"): 0.730143, (22, "full", "B"): 0.904356,
              (1, "t2019", "A"): 0.298536, (5, "t2019", "A"): 0.407206, (22, "t2019", "A"): 0.462513}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p: Path, columns: list | None = None) -> pd.DataFrame:
    """parquet со строками `date < 2026-02-04` (предикат при чтении); отложенная выборка не открывается."""
    bound = chtenie.LIMIT + pd.Timedelta(days=1)
    d = pd.read_parquet(p, columns=columns, filters=[("date", "<", bound)])
    d["date"] = pd.to_datetime(d["date"])
    return d


def versii() -> dict:
    """id → (путь, sha) версий сессии из VERSII.csv."""
    v = pd.read_csv(VERSII)
    s = v[v["src"].isin(["session", "session_seeds"])]
    return {r.id: (r.path, r.series_id.removeprefix("sha256:")) for r in s.itertuples()}


def zapiska_sha() -> dict:
    """имя файла HAR-J → sha256 из записки."""
    return dict(re.findall(r"^(HARJ_\S+\.parquet) — ([0-9a-f]{64})$", ZAPISKA.read_text(encoding="utf-8"), re.M))


def lgbm_series(vid: str, rel: str | None) -> tuple[pd.DataFrame, str, str]:
    """(ряд, путь, sha); у версий сессии — сверка sha с VERSII до чтения."""
    exp = None
    if rel is None:
        rel, exp = versii()[vid]
    p = REPO / rel
    got = sha(p)
    if exp is not None and got != exp:
        raise ValueError(f"{vid}: sha256 {got} ≠ записанному {exp}; данные не читались")
    return read(p), rel, got


def harj_series(h: int, t19: bool = False) -> tuple[pd.DataFrame, str, str]:
    name = f"{HJ_PREFIX}_{'T2019_' if t19 else ''}h{h}.parquet"
    p = RYADY / name
    got, exp = sha(p), zapiska_sha()[name]
    if got != exp:
        raise ValueError(f"{name}: sha256 {got} ≠ записке {exp}; данные не читались")
    return read(p), str(p), got


def _row(ver, h, role, window, reading, res, src, digest) -> dict:
    return {"version": ver, "h": h, "role": role, "window": window, "reading": reading, "m17": res["m17"], "n": res["n"],
            "source": src, "sha256": digest}


def recorded_t19() -> dict:
    """Записанные числа отдельного прогона теста 2019 LightGBM: id → М17 (строки D `ITOG_2019.csv`; h1 вариант б — `T19.csv`)."""
    it = pd.read_csv(REPO / "docs/plany/lgbm/itog/ITOG_2019.csv")
    out = {r.id: r.view_a_m17 for r in it.itertuples() if str(r.definition).startswith("D:")}
    t = pd.read_csv(REPO / "docs/plany/lgbm/t19/T19.csv")
    b = t[(t["version"] == "H1-5.OBA") & t["variant"].str.startswith("б")]
    out["H1-5.OBA.b"] = float(b["m17_t19"].iloc[0])
    return out


def build() -> pd.DataFrame:
    """Длинная таблица: версия × окно × чтение; строки теста 2019 из full и отдельный прогон."""
    out = []
    for vid, h, rel, tcol, fcols, role in LGBM:
        d, src, dg = lgbm_series(vid, rel)
        for w in ("full", "dev", "t2019"):
            for r in chtenie.READINGS:
                if w == "t2019" and r == "B":
                    continue
                res = chtenie.m17(d, r, w, tcol, fcols)
                out.append(_row(vid, h, role, w if w != "t2019" else "t2019_iz_full", r, res, src, dg))
    rec = recorded_t19()
    for vid, h, *_ in LGBM:
        for key, var in ((vid, "t2019_otd"), (vid + ".b", "t2019_otd_b")):
            if key in rec:
                out.append({"version": vid, "h": h, "role": "записано", "window": var, "reading": "A", "m17": rec[key], "n": 4284,
                            "source": "ITOG_2019.csv / T19.csv", "sha256": ""})
    for h in (1, 5, 22):
        d, src, dg = harj_series(h)
        for w in ("full", "dev", "t2019"):
            for r in chtenie.READINGS:
                if w == "t2019" and r == "B":
                    continue
                out.append(_row("HAR-J K14.W62", h, "новая HAR-J", w if w != "t2019" else "t2019_iz_full", r,
                                chtenie.m17(d, r, w, "tp"), src, dg))
        d, src, dg = harj_series(h, t19=True)
        res = chtenie.m17(d, "A", "t2019", "tp")
        out.append(_row("HAR-J K14.W62", h, "новая HAR-J", "t2019_otd", "A", res, src, dg))
    return pd.DataFrame(out)
