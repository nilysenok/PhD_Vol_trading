"""W2-G, склад признаков клеток (карточка `docs/otchety/harj_struct/W2/G/CARD.md`, разд. «Формула клеток», «Ряды»): по сессиям SBER — L клеток от θ^Y каждого года Y и L^G.
Статус: DEVELOPMENT / HISTORICAL. Цели t⁺ не читаются: только бары SBER M10 ≤ 18:40 через `wa_data.prepare` (без изменений) и θ^Y_dyn из метаданных склада W1-A (`wa_data.load`, sha склада пишется).
Виды (колонка `<вид>_<Y>`): c11, c10, c01, c00 — фиксированные θ^Y_dyn (а); r01, r10, r00 — сопоставимое переобучение (б) по `wg_filt.REFIT` на сессиях < 01.01.Y; c11 обязан совпасть с `dyn_Y` W1-A побитно.
Перестановка — π^j (`wg_filt.permute`), в складе j = 0 (= W1-A1b); другие j — `cells(prep, th, j, kinds)` в памяти (`wg_perm`).
Склад: parquet, версия "wg-1" в метаданных (`v`, `code_sha256`, `bars_sha256`, `wa_state_sha256`, `theta` (dyn и refit), `fit`, `j`, `built_at`); читатель отказывает при другой версии или sha кода.
API: `KINDS`, `FIXED`, `REFITS`, `theta_w1() -> ({Y: θ_dyn}, sha)`; `cells(prep, th_dyn, j=0, kinds=KINDS, years=YEARS) -> (df, meta)`; `write(path)`; `load(path) -> (df, meta)`; `y_of(df, kind, Y)`.
Запуск: python3 -W ignore -m models_v2.s18.wg_data --write-scratch | --write (после регистрации) | --info"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import rr_data as RR
from models_v2.s18 import wa_data as WD
from models_v2.s18 import wa_filt as WF
from models_v2.s18 import wg_filt as GF

ROOT = WD.ROOT
OUT = ROOT / "data/regen/harj_struct/W2/G/state/wg_state.parquet"     # подкаталог: оценщик берёт *.parquet верхнего уровня как ряды
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w2/g/wg_state.parquet")
VERSION, YEARS = "wg-1", WD.YEARS
FIXED, REFITS = ("c11", "c10", "c01", "c00"), ("r01", "r10", "r00")
KINDS = FIXED + REFITS


def code_sha() -> str:
    h = hashlib.sha256()
    for n in ("wa_filt", "wa_data", "wg_filt", "wg_data"):
        h.update((Path(__file__).parent / (n + ".py")).read_bytes())
    return h.hexdigest()


def theta_w1() -> tuple:
    st, md = WD.load(WD.OUT)
    return {int(Y): np.asarray(v["dyn"], float) for Y, v in md["theta"].items()}, hashlib.sha256(Path(md["path"]).read_bytes()).hexdigest()


def cells(prep: dict, th_dyn: dict, j: int = 0, kinds=KINDS, years=YEARS) -> tuple:
    p, days = prep, prep["days"]
    pa_, plm = GF.permute(p, j)
    data = {1: (p["a"], p["lm"]), 0: (pa_, plm)}
    rs = {1: GF.resets(p, 1), 0: GF.resets(p, 0)}
    out = {"date": days.to_numpy("datetime64[ns]"), "seg": p["seg"], "n_bars": p["K"], "LG": np.log(p["rv"] / p["K"])}
    theta, info = {}, {}
    for Y in years:
        s_end, td = int((days < pd.Timestamp(Y, 1, 1)).sum()), th_dyn[Y]
        theta[Y], info[Y] = {"dyn": td.tolist(), "s_end": s_end}, {}
        for k in kinds:
            o, n = int(k[1]), int(k[2])
            a, lm = data[o]
            if k[0] == "c":
                th = td
            else:
                fx = GF.fixed_of(k[1:], td)
                th, fi = GF.fit_fixed(a, lm, p["start"], rs[n], s_end, fx)
                theta[Y][k], info[Y][k] = th.tolist(), dict(fi, bound=GF.at_bound(th, fx))
            out["%s_%d" % (k, Y)] = WF.filt(th, a, lm, p["start"], rs[n])[1]
    return pd.DataFrame(out), dict(theta=theta, fit=info, j=int(j))


def write(path: Path) -> pd.DataFrame:
    src = Src()
    b = src.bars("SBER", LAST_SESSION)
    th, wsha = theta_w1()
    df, meta = cells(WD.prepare(b, src.index_days(LAST_SESSION)), th)
    md = {"v": VERSION, "code_sha256": code_sha(), "bars_sha256": RR.bars_sha(b), "wa_state_sha256": wsha, "theta": json.dumps(meta["theta"]), "fit": json.dumps(meta["fit"]),
          "j": str(meta["j"]), "built_at": datetime.datetime.now().isoformat(timespec="seconds")}
    tab = pa.Table.from_pandas(df, preserve_index=False)
    tab = tab.replace_schema_metadata({**(tab.schema.metadata or {}), **{k.encode(): v.encode() for k, v in md.items()}})
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit("%s существует — перезапись отказана (новая версия — новый файл)" % path)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(tab, tmp)
    tmp.replace(path)
    return df


def read_meta(path: Path) -> dict:
    return {k.decode(): v.decode() for k, v in (pq.read_metadata(path).metadata or {}).items() if k != b"pandas"}


def load(path: Path | None = None) -> tuple:
    path = path or (OUT if OUT.exists() else SCR)
    md = read_meta(path)
    if md.get("v") != VERSION or md.get("code_sha256") != code_sha():
        raise SystemExit("wg_state %s: версия %s / код %s ≠ %s / текущий — пересобрать" % (path, md.get("v"), md.get("code_sha256", "")[:12], VERSION))
    return pd.read_parquet(path), dict(md, theta=json.loads(md["theta"]), fit=json.loads(md["fit"]), path=str(path))


def y_of(df: pd.DataFrame, kind: str, Y: int) -> np.ndarray:
    if kind not in KINDS:
        raise ValueError(kind)
    return df["%s_%d" % (kind, Y)].to_numpy(float) - df["LG"].to_numpy(float)


if __name__ == "__main__":
    if "--write-scratch" in sys.argv:
        print("записано %d сессий в %s" % (len(write(SCR)), SCR))
    elif "--write" in sys.argv:
        from models_v2.s18 import w1_reg
        w1_reg.require("G", "W2-G1a")
        print("записано %d сессий в %s" % (len(write(OUT)), OUT))
    elif "--info" in sys.argv:
        df, md = load()
        print("%s: %d сессий %s…%s, v %s, код %s, склад W1-A %s, j %s" % (md["path"], len(df), df["date"].iloc[0].date(), df["date"].iloc[-1].date(), md["v"], md["code_sha256"][:12],
                                                                       md["wa_state_sha256"][:12], md["j"]))
        for Y, t in md["fit"].items():
            print("  θ^%s: %s" % (Y, "; ".join("%s %s%s" % (k, np.round(md["theta"][Y][k], 4).tolist(), " ГРАНИЦА %s" % v["bound"] if v["bound"] else "") for k, v in t.items())))
    else:
        raise SystemExit("укажите --write-scratch, --write или --info")
