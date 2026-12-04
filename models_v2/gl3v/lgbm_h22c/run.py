"""Весь расчёт листа: ряды → вердикты карточек → таблицы. Файлов не пишет (запись и сверка — в `outputs`)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22c import ryady, svodka, verd as W
from models_v2.gl3v.lgbm_h22c.env import Env, _ql

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
S3_FILE = "data/regen/gl3v_lgbm/h22a/F3_S3.h22.dev.parquet"  # проверенный dev-ряд S3 листа H22A
M17_S3 = 0.500606
SERIES_OUT = ("CAP", "CAL", "S4", "MON.ALL", "EQ.ALL")  # ряды, которые сохраняются на диск


def code_sha() -> str:
    return hashlib.sha256(b"".join(p.read_bytes() for p in sorted(HERE.glob("*.py")))).hexdigest()[:16]


def check_s3(e: Env, s3) -> float:
    """S3 этого листа против проверенного ряда листа H22A (файл); max |ln отношения|."""
    d = pd.read_parquet(REPO / S3_FILE).set_index(["date", "ticker"])["f"].reindex(pd.MultiIndex.from_frame(e.D[["date", "ticker"]])).to_numpy()
    return float(np.abs(np.log(s3 / d)).max())


def flags(e: Env, S: dict, par: dict) -> dict:
    """Вердикты H22-8…H22-12 в порядке зависимости: потолок → календарь (слагаемое) → S4 (состав) → ансамбли под слоями."""
    D, fl = e.D, {}
    ok, why, fl["cap_m"] = W.verdict_cap(D, S)
    fl["cap"] = (ok, why)
    ok, why, fl["cal_m"] = W.verdict_cal(D, S)
    fl["cal"], fl["use_cal"] = (ok, why), bool(ok)
    ryady.s4_series(e, S, par, fl["use_cal"])
    ok, why, fl["s4_m"] = W.verdict_s4(D, S, fl["use_cal"])
    fl["s4"], fl["s4_acc"] = (ok, why), bool(ok)
    ryady.ens_series(e, S, fl["use_cal"])
    ens = {n: W.verdict_ens(e, S, n, fl["s4_acc"], "H22-12" if n == "EQ" else "H22-11") for n in ryady.ENS}
    fl["ens"] = {"MON": W.fmt_ens(ens["MON"], "H22-11", ens["MON25"]), "EQ": W.fmt_ens(ens["EQ"], "H22-12"), "MON25": (None, "вес ¼ — таблица устойчивости")}
    return fl, ens


def build(root, P=None, check_file: bool = True) -> dict:
    """Кадр dev → ряды → вердикты → таблицы. P — панель (для тестов); check_file=False — без сверки S3 с файлом листа H22A (синтетика)."""
    log: list = []
    e = Env(root, log, P)
    S, par = ryady.base_series(e)
    ryady.stage_series(e, S, par)
    fl, ens = flags(e, S, par)
    D = e.D
    stages = pd.DataFrame(svodka.stage_rows(e, S, fl))
    meta = pd.DataFrame([{"строк_dev": len(D), "бумаг": D["ticker"].nunique(), "дата_с": str(D["date"].min().date()), "дата_по": str(D["date"].max().date()), "max_t+": str(D["tp"].max().date()),
                          "M17_dev_F3": round(float(_m17(e, S["F3"])), 6), "M17_dev_S3": round(float(_m17(e, S["S3"])), 6),
                          "S3_против_файла_H22A_max_ln": check_s3(e, S["S3"]) if check_file else float("nan"), "код_sha": code_sha()}])
    return {"e": e, "S": S, "par": par, "fl": fl, "ens": ens, "stages": stages, "verdict": svodka.verdict_table(e, S, fl, ens), "params": svodka.params_table(e, par),
            "calendar": svodka.calendar_table(e), "sats": svodka.saturdays(e), "nest": svodka.nesting(e, S), "meta": meta, "reads": pd.DataFrame(log).drop_duplicates().sort_values("file").reset_index(drop=True)}


def _m17(e: Env, f) -> float:
    return pd.Series(_ql(e.D["rv"], f)).groupby(e.D["ticker"].to_numpy()).mean().mean()


def series_frames(R: dict) -> dict:
    D = R["e"].D
    return {n: D[["date", "ticker", "rv"]].assign(f=R["S"][n]) for n in SERIES_OUT}
