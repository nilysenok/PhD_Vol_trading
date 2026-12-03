"""Р5-T4C6R: сравнение full гибрида цикла 6 с самостоятельными моделями — HAR-J, XGBoost, LightGBM: точная и рекомендованная версии рядом ((98)), резерв B0, F цикла 4. Последний шаг листа.

Всё через `models_v2/gl3v/stat/` без правки: `ni_fix.most_accurate` (точная по М17 dev), `tek_rows.base_version` (рекомендованная), `S.version_frames` (full), `final_rows.compare` (DM по D_t М17, бутстрап, интервал).
Ряд гибрида — F из снимка цикла 5 (F ≡ B0, если на dev ничего не принято). Холм — по объявленному семейству из 18 строк (3 h × 3 модели × {точная, рекомендованная}); m = 18 объявлено здесь, строки резерва и цикла 4 — справочные.
FIX — на момент записи: sha трёх файлов в шапке `C6_CMP.md`. `--check` пересчитывает под живым манифестом, если sha FIX совпал; иначе (FIX переиздан после записи, классы № 178/215) — под манифестом выпуска с записанным sha из архива `FIX/arhiv` (`repfix9.resolve`); нет архива — отказ.
"""
from __future__ import annotations

import hashlib
import io

import numpy as np
import pandas as pd

from models_v2.gl3v.common import stats
from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c9 import repfix9 as FX
from models_v2.gl3v.t4c4 import tabs
from models_v2.gl3v.stat import final_rows as FR, final_stat as FS, ni_fix, series as S, tek_rows
from models_v2.gl3v.t4c6 import ladder as LD, rep_full, rep_tab as T

MODELS = ("HAR-J", "XGBoost", "LightGBM")
M_FAMILY = 18
COLS = ["h", "model", "kind", "base", "m17_hyb", "m17_base", "delta_pct", "T", "dm_hln", "p1", "p_holm", "p_boot", "p_boot_holm", "ci_lo", "ci_hi", "status", "data", "note"]
DOC = C2.ROOT / "docs/otchety/gl3v/T4/C6"


def fix_sha() -> str:
    return hashlib.sha256("".join(f"{h}:{C2.sha_file(S.FIX / f'FIX_h{h}.json')}" for h in LD.HS).encode()).hexdigest()[:16]


def frame(key: pd.DataFrame, lf: np.ndarray) -> list:
    d = pd.DataFrame({"date": pd.to_datetime(key["date"]), "ticker": key["ticker"].to_numpy(), "rv": key["y"].to_numpy(float), "f": np.exp(np.asarray(lf, float))})
    return [d[d["date"].dt.year.between(2017, S.LAST)].reset_index(drop=True)]


def base_of(h: int, model: str, kind: str) -> tuple:
    v = ni_fix.most_accurate(h, model) if kind == "точная" else tek_rows.base_version(h, model)
    over = tek_rows.OVERRIDE.get((h, v["series_id"], v["kl"]))
    return (lambda: [S.read_frame(over)] if over else S.version_frames(v, "full")), f"{v['series_id']} ({v['kl']})"


def rows() -> list:
    out = []
    for h in LD.HS:
        key, ser = rep_full.inputs(h, T.dev_unit(h))
        hy = frame(key, ser["F"])
        for m in MODELS:
            for kind in ("точная", "рекомендованная"):
                fn, bid = base_of(h, m, kind)
                out.append(FR.compare(dict(h=h, model=m, kind=kind, base=bid), lambda hy=hy: hy, fn, h, "full"))
        for lab, k in (("резерв B0", "B0"), ("F цикла 4", "F4")):
            out.append(FR.compare(dict(h=h, model=lab, kind="справочно", base=lab), lambda hy=hy: hy, lambda k=k, key=key, ser=ser: frame(key, ser[k]), h, "full"))
    return out


def adjust(rs: list) -> None:
    ix = [i for i, r in enumerate(rs) if r["kind"] != "справочно" and "p1" in r]
    ph = stats.holm(np.asarray([rs[i]["p1"] for i in ix], float), M_FAMILY)
    pb = stats.holm(np.asarray([rs[i]["p_boot"] for i in ix], float), M_FAMILY)
    for i, a, b in zip(ix, ph, pb):
        rs[i] |= {"p_holm": float(a), "p_boot_holm": float(b), "status": FS.status_of(float(a), rs[i]["p_boot"])}


def table(rs: list) -> pd.DataFrame:
    d = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rs])
    return d.rename(columns={"m17_new": "m17_hyb"}).reindex(columns=COLS)


def md_of(csv: str, sha_fix: str) -> str:
    d = pd.read_csv(io.StringIO(csv))
    head = ["# Гибрид, цикл 6: full против самостоятельных моделей — точные и рекомендованные версии ((98)), резерв, цикл 4", "",
            f"FIX на момент записи: sha {sha_fix} (`FIX_h{{1,5,22}}.json`, `stat.series.FIX`). Таблица `C6_CMP.csv`: sha256 {hashlib.sha256(csv.encode()).hexdigest()[:16]}.",
            f"Гибрид — F цикла 6 из снимка цикла 5 (F ≡ B0 = резерв (47), если на dev ничего не принято). Холм — m = {M_FAMILY} (объявлено: 3 h × 3 модели × {{точная, рекомендованная}}); бутстрап — `stat`. "
            "Δ % = (М17 гибрида / М17 базы − 1): минус — гибрид лучше. Окно full 2017–2025 по дате (stat читает строки ≤ 2025); числа SBER и панели — не подтверждение.", ""]
    for h in LD.HS:
        x = d[d["h"] == h].drop(columns=["h"])
        head += [f"## h = {h}", x.round(4).to_markdown(index=False), ""]
    return "\n".join(head)


def outputs(check: bool = False) -> dict:
    md_p, csv_p = DOC / "C6_CMP.md", DOC / "C6_CMP.csv"
    if check and md_p.exists() and csv_p.exists():
        old = md_p.read_text(encoding="utf-8")
        rec = next((ln.split("sha ")[1].split(" ")[0] for ln in old.splitlines() if ln.startswith("FIX на момент записи")), "")
        if rec != fix_sha():                                       # FIX переиздан: пересчёт под манифестом СВОЕГО выпуска (архив по sha шапки), нет архива — `FixNotFound`
            with S.use_snapshot(FX.snapshot_of(FX.resolve(rec))):
                return _build(rec)
    return _build(fix_sha())


def _build(sha_fix: str) -> dict:
    rs = rows()
    adjust(rs)
    csv = table(rs).to_csv(index=False)
    return {"C6_CMP.csv": csv, "C6_CMP.md": md_of(csv, sha_fix) + "\n"}
