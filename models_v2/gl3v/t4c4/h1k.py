"""Р4-T4C4a: гибрид h1 (D1 над B0 = L, цепочка заморожена на dev цикла 2) на ключах `FIX_h1.json` — 39 488 строк (толкование (60)); спецификация — `C4_CARD.md` разд. 8.

  python3 -W ignore -m models_v2.gl3v.t4c4.h1k run   ворота (4 пары `T4C4K.*.full` зарегистрированы) -> расчёт -> новые файлы -> результаты в реестр
Запускать через журнал: `python3 -W ignore -m models_v2.gl3v.common.zapusk start --task R4T4C4a-h1k ... -- python3 -W ignore -m models_v2.gl3v.t4c4.h1k run`.

Ключи: дата ≤ 2025-12-31, t⁺ ≤ 2026-02-27 (`frame.scope_cuts('full')`); цель — факт ряда H (шкала О); бары M10 ≤ 2025-12-31 (склад full). На строках без состояния D1 F = B0 (↺ (48)).
Рядом: те же ряды на подмножестве t⁺ ≤ 2025-12-31 (`sens`) и сверка F, B0, L, D1r, C1k с прежним расчётом `T4C3H1.full_h1_O` на общих ключах (`prev`, ожидается 0,0).
Ряды: H, X, L, B0 (= L), F, D1r, C1k, C2k (19 блочных перестановок `xD`). Ряд пишется только в новые файлы `T4C4K.full_h1.pkl/.parquet` (перезапись отказана).
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr, wf
from models_v2.gl3v.t4c2 import chan as C2, fullrun as FR1, hrun, m10full as MF
from models_v2.gl3v.t4c3 import frame as FR3, h1 as H1
from models_v2.gl3v.t4c4 import fixarch as CH, frame as FR4, reg

OUT = C2.ROOT / "data/regen/gl3v/T4"
PKL, PQ = OUT / "T4C4K.full_h1.pkl", OUT / "T4C4K.full_h1.parquet"
H, N_KEYS, SAME = 1, 39488, ("F", "B0", "L", "D1r", "C1k")


def gate(path: Path = reestr.REESTR) -> None:
    """Версии каналов — наиболее точные; B0 = L; цепочка C2 = D1 над L; 4 пары зарегистрированы; карточка, каналы и код те же."""
    if not hrun.fixed(H):
        raise C2.NotFrozen("нет FIX_h1.json с коммитом")
    vers = CH.check_versions(H)
    if min(vers, key=lambda r: vers[r]["m17_dev"]) != "L":
        raise C2.NotFrozen(f"B0 по FIX dev не L: {vers}")
    u = FR1.dev_unit()
    if u["chain"] != ["D1"] or u["b0"] != "L":
        raise C2.NotFrozen(f"цепочка C2 {u['chain']}, B0 {u['b0']}: ожидается ['D1'] над L")
    rows = {r["id"]: r for r in reestr.read(path) if r["kind"] == "reg" and r.get("h") == str(H)}
    miss = [i for i in reg.k_ids() if i not in rows]
    if miss:
        raise C2.NotFrozen(f"не зарегистрировано до расчёта: {miss}")
    sp, sc = reg.params_sha((H,)), reg.k_code_sha()
    if any(rows[i]["params_sha"] != sp or rows[i]["code_sha"] != sc for i in reg.k_ids()):
        raise C2.NotFrozen("карточка, каналы, FIX или код изменены после регистрации")


def prepare(scope: str = "full"):
    cut, tpc = FR4.scope_cuts(scope)
    m10 = MF.load()
    fr = FR3.with_state(FR4.base_frame(H, scope), m10)
    FR4.check_target(fr, FR4.target_ref(H, cut, tpc))
    return fr, list(wf.walk(fr, "full", freq="M")), FR3.channels(fr)["geo"], FR3.hist_of(m10)


def sensitivity(fr: pd.DataFrame, ser: dict) -> dict:
    """Те же ряды на подмножестве t⁺ ≤ 2025-12-31: таблицы М17 (ряды не пересчитываются — F зависит только от прошлого)."""
    keep = (fr["tp"] <= FR4.END).to_numpy()
    sub = fr[keep].reset_index(drop=True)
    tb = FR1.tables(sub, {k: np.asarray(v)[keep] for k, v in ser.items()})
    return dict(n=int(keep.sum()), m17=tb["m17"], m17_no2022=tb["m17_no2022"], d1=tb["d1"])


def prev_check(fr: pd.DataFrame, ser: dict) -> dict:
    """Сверка с прежним расчётом `T4C3H1.full_h1_O` на общих ключах: максимум |разности| ln-рядов F, B0, L, D1r, C1k."""
    with open(H1.PKL, "rb") as f:
        old = pickle.load(f)
    k = fr[["date", "ticker"]].reset_index().merge(old["key"][["date", "ticker"]].reset_index(), on=["date", "ticker"], suffixes=("", "_old"))
    out = {"n_common": int(len(k)), "n_old": int(len(old["key"]))}
    for n in SAME:
        out[n] = float(np.abs(np.asarray(ser[n])[k["index"].to_numpy()] - np.asarray(old["series"][n])[k["index_old"].to_numpy()]).max())
    return out


def compute() -> dict:
    fr, steps, comp, hist = prepare()
    if len(fr) != N_KEYS:
        raise C2.SpecMismatch(f"ключей {len(fr)}, ожидается {N_KEYS} (FIX_h1.json, толкование (60))")
    ser = {k: np.asarray(v) for k, v in H1.series_of(fr, steps, comp, "L", hist).items()}
    tb = FR1.tables(fr, ser)
    c2 = H1.c2_full(fr, steps, comp["L"], {"m17": float(tb["m17"]["F"]), "d1": float(tb["d1"]["F"])})
    return dict(h=H, scale="O", b0="L", chain=["D1"], series=ser, key=fr[["date", "ticker", "y", "tp"]].copy(), m17=tb["m17"], m17_no2022=tb["m17_no2022"], d1=tb["d1"],
                by_year=tb["by_year"], by_ticker=tb["by_ticker"], by_ticker_no2022=tb["by_ticker_no2022"], c2=c2, pit=H1.pit_check(fr, steps, ser, "L"), sens=sensitivity(fr, ser),
                prev=prev_check(fr, ser), n_rows=len(fr), n_no_state=int(fr["xD"].isna().sum()), n_no_state_tp=int(fr.loc[fr["tp"] <= FR4.END, "xD"].isna().sum()),
                n_seeds=fr.attrs.get("n_seeds"), code_sha=reg.k_code_sha(), params_sha=reg.params_sha((H,)))


def save(r: dict) -> None:
    if r["pit"]["max_abs"] != 0.0:
        raise RuntimeError(f"PIT-сверка не побитная: {r['pit']}")
    bad = {k: v for k, v in r["prev"].items() if k in SAME and v > 1e-9}
    if bad:
        raise RuntimeError(f"расхождение с прежним расчётом на общих ключах (разобрать до записи): {bad}")
    with open(PKL, "xb") as f:
        pickle.dump(r, f)
    r["key"].rename(columns={"y": "rv"}).assign(**{f"f_{k}": np.exp(v) for k, v in r["series"].items()}).to_parquet(PQ, index=False)
    for i, v in zip(reg.k_ids(), (r["d1"]["F"], r["d1"]["D1r"], r["d1"]["C1k"], float(np.mean(r["c2"]["d1_perm"])))):
        reestr.record(i, float(v), h=H)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        gate()
        if PKL.exists() or PQ.exists():
            raise FileExistsError("результат h1 на ключах FIX уже записан: перезапись отказана")
        res = compute()
        save(res)
        print("rows", res["n_rows"], "no_state", res["n_no_state"], "pit", res["pit"], "prev", res["prev"])
        print(pd.DataFrame({"m17": res["m17"], "m17_no2022": res["m17_no2022"]}).round(5))
        print("c2 p", res["c2"]["p"], "n_le", res["c2"]["n_le"])
    else:
        raise SystemExit(__doc__)
