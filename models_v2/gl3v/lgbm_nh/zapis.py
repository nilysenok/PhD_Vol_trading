"""Запись файлов опоры `OPORA_h{h}.parquet`, `OPORA_T2019_h{h}.parquet` и `.json` рядом (версия, sha256 панели и шести рядов HAR-J, число строк, время, сверка).

Файл пишется только после `pit.check` и охраны дат; сверка с опубликованным рядом попадает в json, но решение «сходится или нет» принимает тест.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import build as B, har, panel as P, pit, sverka as S

VERSION = "lgbm_nh.opora.1 / K14.L6250.J5-6-8-10-12.W62.U125 / Т68"
DEFAULT_OUT = P.ROOT / "data/regen/gl3v_lgbm/nh/opora"


def code_sha() -> str:
    hh = hashlib.sha256()
    for n in ("panel", "har", "anchors", "build", "pit", "sverka", "zapis"):
        hh.update(n.encode() + b":" + (Path(__file__).parent / f"{n}.py").read_bytes())
    return hh.hexdigest()


def counts(df: pd.DataFrame) -> dict:
    """Строки с опорой и без (по причинам): общее число и по причинам."""
    return {"strok": int(len(df)), "s_oporoj": int(df["f"].notna().sum()), "bez_opory": int(df["f"].isna().sum()),
            "prichiny": {k: int(v) for k, v in df.loc[df["f"].isna(), "prichina"].value_counts().items()},
            "rannih_s_oporoj": int(((df["rannij"] == 1) & df["f"].notna()).sum())}


def _meta(df: pd.DataFrame, h: int, t2019: bool, shas: dict, panel_sha: str, cmp: dict) -> dict:
    return {"version": VERSION, "h": h, "variant": "T2019" if t2019 else "full", "panel_sha256": panel_sha, "ryady_harj_sha256": shas,
            "spec": {"lam": har.SPEC.lam, "lagi": list(har.SPEC.lagi), "k_up": har.SPEC.k_up, "n_min": har.SPEC.n_min, "window_months": har.SPEC.window_months},
            "limit": str(P.LIMIT.date()), "date_min": str(df["date"].min().date()), "date_max": str(df["date"].max().date()), "tp_max": str(df["tp"].max().date()),
            "counts": counts(df), "sverka_s_ryadom": cmp, "pit": pit.violations(df), "code_sha256": code_sha(), "time": datetime.now().isoformat(timespec="seconds")}


def write_all(out_dir: Path = DEFAULT_OUT, p: pd.DataFrame = None) -> dict:
    """Строит и пишет 12 файлов; возвращает {имя: число строк}. Нарушение PIT или даты позже 2026-02-03 — отказ до записи."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = P.read_panel() if p is None else p
    panel_sha, shas, res = P.sha_file(P.PANEL_PATH), S.series_shas(), {}
    for h in P.HORIZONS:
        gen = B.build(p, h)
        t19 = B.build_t2019(p, h, general=gen)
        for name, df, t in ((f"OPORA_h{h}", gen, False), (f"OPORA_T2019_h{h}", t19, True)):
            P.assert_limit(df["date"], name, P.LIMIT), P.assert_limit(df["tp"], name, P.LIMIT)
            pit.check(df)
            cmp = S.compare(df, S.published(h, t), years=(2018, 2019) if t else S.FULL_YEARS)
            df.to_parquet(out_dir / f"{name}.parquet", index=False)
            (out_dir / f"{name}.json").write_text(json.dumps(_meta(df, h, t, shas, panel_sha, cmp), ensure_ascii=False, indent=1), encoding="utf-8")
            res[name] = len(df)
    return res
