"""Z10 (К10): панели круга 7 `data/regen/gl3v_gibrid/panel_r7/PANEL_R7_{full,T2019,Y2026}_h{1,5,22}.parquet` — панели `panel_r` (те же ключи и столбцы, побитно) плюс новые ряды XGBoost.

`python3 -m models_v2.gl3v.gibrid.rasshir7` — строит панели, пишет `SHA_PANEL_R7.csv`, `SDVIG_R7.csv` (проверка сдвига новых столбцов, как в `RASSHIR.md`) в `docs/plany/gibrid/krug_7/`.
`--check` — пересобирает в памяти и сверяет с записанными панелями; rc 0 — всё совпало. Панели `panel_r` не меняются.
Новое: `f_xgb_opora_dev` (h22; столбец `f_dev` рядов `OPORA_LOGHAR` записки Г-002 — опора в лучшей по dev форме; full и T2019, в Y2026 опоры нет — NaN) и для Y2026 `f_xgb` (версия XGBoost за 05.01–03.02.2026;
`f_h1_xgb` и `f_h5_xgb` в Y2026 — тот же ряд на более короткие горизонты, по ключу). Ряд 2026 года в файлах не записан — он берётся из готовых ячеек `period2/cells` копии XGBoost её же функцией
`st39_period.version_frame` (чтение готовых прогнозов и формы T2v/T2a по готовым остаткам; обучения нет) в отдельном процессе и кладётся в `XGB_VERSIYA_2026_h*.parquet`; данные после 03.02.2026 не читаются.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from . import puti, rasshir_ryady as R, rasshir_sdvig as SD, rasshir_sostoyanie as SS

XGB_REPO = puti.UP / "PhD_Vol_trading_gl3v_xgb"
X032 = R.XB / "ryady_x032"
PANEL_R = puti.REPO / "data/regen/gl3v_gibrid/panel_r"
OUT = puti.REPO / "data/regen/gl3v_gibrid/panel_r7"
OUT_T = puti.REPO / "docs/plany/gibrid/krug_7"
PERIODY, GOR = ("full", "T2019", "Y2026"), (1, 5, 22)
NOVYE = ("f_xgb_opora_dev", "f_xgb", "f_h1_xgb", "f_h5_xgb")
_SKRIPT = """
import json, sys, os
XGB, out = sys.argv[1], sys.argv[2]
sys.dont_write_bytecode = True
sys.path.insert(0, XGB)
os.chdir(XGB)
from models_v2.gl3v.xgbtik import st39_period as P
v, num = P.vybor(), {}
for h in (1, 5, 22):
    st, fm, _ = v[h]
    fr, got, left = P.version_frame(st, fm, h)
    s = P.select_period(fr)
    num[h] = dict(stupen=st, forma=fm, zapolneno=int(got), bez_celi=int(left), **P.numbers(fr))
    s[s['date'].dt.year == 2026][['ticker', 'date', 'tdate', 'rv', 'f']].rename(columns={'tdate': 'tp'}).to_parquet(f'{out}/XGB_VERSIYA_2026_h{h}.parquet', index=False)
json.dump(num, open(f'{out}/XGB_VERSIYA_2026.json', 'w'), indent=1)
"""


def fajl(period: str, h: int):
    return OUT / f"PANEL_R7_{period}_h{h}.parquet"


def xgb_2026() -> dict:
    """h → строки версии XGBoost с датой прогноза 2026 года и целью не позже 03.02.2026 (ticker, date, tp, rv, f). Нет кэша — готовые ячейки читает копия XGBoost в отдельном процессе (cwd — её корень, байткод не пишется)."""
    OUT.mkdir(parents=True, exist_ok=True)
    if not all((OUT / f"XGB_VERSIYA_2026_h{h}.parquet").exists() for h in GOR):
        env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([sys.executable, "-c", _SKRIPT, str(XGB_REPO), str(OUT)], cwd="/tmp", env=env, check=True)
    out = {h: pd.read_parquet(OUT / f"XGB_VERSIYA_2026_h{h}.parquet") for h in GOR}
    for h, d in out.items():
        if d["date"].max() > pd.Timestamp("2026-02-03") or d["tp"].max() > pd.Timestamp("2026-02-03") or d.duplicated(["ticker", "date"]).any():
            raise ValueError(f"h{h}: ряд версии 2026 года — даты позже 03.02.2026 или повтор ключа")
    return out


def opora_dev(period: str, p: pd.DataFrame) -> np.ndarray:
    """`f_dev` рядов OPORA_LOGHAR h22 по ключу панели: full — `OPORA_LOGHAR_h22`; T2019 — год 2019 из `OPORA_LOGHAR_T2019_h22`, 2018 — из общего прогона; Y2026 — NaN (рядов опоры на 2026 год нет)."""
    if period == "Y2026":
        return np.full(len(p), np.nan)
    f = R.chitat(X032 / "OPORA_LOGHAR_h22.parquet")[["ticker", "date", "f_dev"]]
    if period == "T2019":
        t = R.chitat(X032 / "OPORA_LOGHAR_T2019_h22.parquet")[["ticker", "date", "f_dev"]]
        f = pd.concat([f[f["date"].dt.year < 2019], t], ignore_index=True)
    if f.duplicated(["ticker", "date"]).any():
        raise ValueError("f_dev: повтор ключа")
    return p[["ticker", "date"]].merge(f, on=["ticker", "date"], how="left")["f_dev"].to_numpy()


def po_klyuchu(p: pd.DataFrame, d: pd.DataFrame) -> np.ndarray:
    return p[["ticker", "date"]].merge(d[["ticker", "date", "f"]], on=["ticker", "date"], how="left")["f"].to_numpy()


def postroit(period: str, h: int, x26: dict) -> pd.DataFrame:
    """Панель `panel_r` + новые столбцы: старые столбцы и порядок строк не меняются."""
    p = pd.read_parquet(PANEL_R / f"PANEL_R_{period}_h{h}.parquet")
    if h == 22:
        p["f_xgb_opora_dev"] = opora_dev(period, p)
    if period == "Y2026":
        p["f_xgb"] = po_klyuchu(p, x26[h])
        for g in (1, 5):
            if g < h:
                p[f"f_h{g}_xgb"] = po_klyuchu(p, x26[g])
    return p


def proverit_stolbcy(period: str, h: int, p: pd.DataFrame) -> None:
    """Новые столбцы: без NaN там, где ряд должен быть (full, T2019, Y2026 версия), положительные; старые — побитно прежние (в Y2026 заполняемые столбцы XGBoost в `panel_r` были пусты)."""
    old = pd.read_parquet(PANEL_R / f"PANEL_R_{period}_h{h}.parquet")
    zapolnyaemye = [c for c in ("f_xgb", "f_h1_xgb", "f_h5_xgb") if period == "Y2026" and c in old.columns]
    for c in zapolnyaemye:
        if old[c].notna().any():
            raise ValueError(f"{period} h{h} {c}: в panel_r не пуст")
    ostalnye = [c for c in old.columns if c not in zapolnyaemye]
    pd.testing.assert_frame_equal(p[ostalnye], old[ostalnye], check_exact=True)
    for c in (x for x in NOVYE if x in p and x not in ostalnye):
        v = p[c]
        pust = c == "f_xgb_opora_dev" and period == "Y2026"  # рядов опоры на 2026 год нет
        if pust and v.notna().any():
            raise ValueError(f"{period} h{h} {c}: должен быть пуст")
        if not pust and (v.isna().any() or (v <= 0).any()):
            raise ValueError(f"{period} h{h} {c}: NaN или ≤ 0 ({int(v.isna().sum())})")


def sdvig(p: pd.DataFrame, cols, hist: pd.DataFrame, period: str, h: int) -> pd.DataFrame:
    return SD.korrelyaciya(p, [c for c in cols if c in p and p[c].notna().any()], hist).assign(period=period, h=h)


def main(argv: list) -> int:
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    x26, hist, ok, shas, sd = xgb_2026(), SS.istoriya(), True, [], []
    for period in PERIODY:
        for h in GOR:
            p = postroit(period, h, x26)
            proverit_stolbcy(period, h, p)
            f = fajl(period, h)
            if check:
                same = f.exists() and pd.read_parquet(f).equals(p)
                ok &= same
                print(f"{f.name}: {'совпал' if same else 'РАСХОДИТСЯ'}")
            else:
                f.parent.mkdir(parents=True, exist_ok=True)
                p.to_parquet(f, index=False)
            if not check:
                shas.append(dict(period=period, h=h, strok=len(p), novye=" ".join(c for c in NOVYE if c in p and p[c].notna().any()), sha256=puti.sha256(f)))
            sd.append(sdvig(p, NOVYE, hist, period, h))
    if not check:
        OUT_T.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(shas).to_csv(OUT_T / "SHA_PANEL_R7.csv", index=False)
        pd.concat(sd, ignore_index=True).to_csv(OUT_T / "SDVIG_R7.csv", index=False)
        print(pd.concat(sd, ignore_index=True)[["period", "h", "stolbec", "smax", "n", "verdikt"]].to_string(index=False))
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
