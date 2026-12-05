"""Лист В15-S0: счёт h22 на dev — известные ответы, строки «сама» и «членом ансамбля» (¹⁄₃ в лог-шкале с F3, MON, как у H22-45…48) против ENS.K; база с исключением пар IRAO — ENS.Kx; оценка утечки.

Кадр, слои, ENS.K и ряды F3x, MONx — функции `lgbm_h22h.score`, `lgbm_h22n.ens`, `lgbm_h22c.verd` (импорт без правки). Файлы — `docs/plany/lgbm/s0/S0_*_H22.csv`.
Условия: R2 (а)–(д), (е) без 2020, (ж) контроль S0-2 (только 23 признака) меньше половины эффекта (для S0-1, S0-3). S0-0 — «с утечкой, не кандидат»: итог всегда «—».
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22c import verd as WV
from models_v2.gl3v.lgbm_h22h import score as H, store as HS
from models_v2.gl3v.lgbm_h22n import ens as E
from models_v2.gl3v.lgbm_s0 import fit

SEEDS = load.SEEDS
VARS = ("S0-1", "S0-2", "S0-3", "S0-0")
CTL = {"S0-1": "S0-2", "S0-3": "S0-2"}
NOTE = {"S0-0": "с утечкой, не кандидат", "S0-3": "условный: 20 признаков без доказанной даты", "S0-2": "контроль: только 23 собственных", "S0-1": "кандидат"}
DOC = fit.REPO / "docs/plany/lgbm/s0"
PRINTED = "moex_volatility/data/predictions/walk_forward/lightgbm_h22_annual.parquet"
M17_PRINTED_DEV = 0.5331650989924791


def repro_printed(root) -> dict:
    """Воспроизведение сохранённого ряда печатного S0 на строках dev: М17 печатного ряда, `T3.S0.h22.s42`, max |Δ ln F| (ряды обязаны совпасть)."""
    import pyarrow.dataset as ds
    cut = pd.Timestamp("2021-11-30")
    pr = ds.dataset(Path(root) / PRINTED).to_table(filter=ds.field("date") <= cut.to_pydatetime()).to_pandas()
    s0 = load.read_series(root, load.T3 + "T3.S0.h22.s42.parquet")
    m = s0.merge(pr, on=["date", "ticker"], how="inner")

    def m17(df, f, rv):
        r = df[rv] / df[f]
        return float((r - np.log(r) - 1).groupby(df["ticker"]).mean().mean())

    return {"строк": len(m), "M17_печатный": m17(m, "rv_pred", "rv_actual"), "M17_T3.S0.h22.s42": m17(m, "f", "rv"), "max_dlnF": float(np.abs(np.log(m["f"] / m["rv_pred"])).max()),
            "печатный_известный_ответ": M17_PRINTED_DEV, "совпало": bool(abs(m17(m, "rv_pred", "rv_actual") - M17_PRINTED_DEV) < 5e-7 and len(m) == len(s0))}


def known(root) -> dict:
    """Первая строка счёта: ENS.K М17 dev (0,434424) и воспроизведение печатного ряда S0."""
    e, S, _ = H.world(root, [])
    b = H.base_check(e, S)
    return {"ENS.K": {**b, "известный_ответ": H.M17_BASE, "совпало": bool(abs(b["m17"] - H.M17_BASE) < H.TOL and b["dlnf"] < 1e-9)}, "S0_печатный": repro_printed(root)}


def series(e, root, v: str) -> tuple:
    """(геом. среднее зёрен, {зерно: ряд}) варианта v на ключах кадра dev; нечисловой прогноз — отказ."""
    frames, _ = fit.load(root, v, 22, "P")
    xs = {s: E.align(e.D, frames[s]) for s in SEEDS}
    if not all(np.isfinite(a).all() for a in xs.values()):
        raise SystemExit(f"отказ: нечисловой прогноз {v}")
    return E.geo(list(xs.values())), xs


def add_x(e, S: dict, xx: dict, name: str, x: np.ndarray, xs: dict) -> None:
    """S[name.memx] (F3x, MONx, ряд с весом ⅓ под слоями ENS.K) и по зёрнам."""
    S[f"{name}.memx"] = H.layered(e, E.ens3(xx["F3x"][0], xx["MONx"][0], x, 1 / 3))
    for s in SEEDS:
        S[f"{name}.memx.{s}"] = H.layered(e, E.ens3(xx["F3x"][1][s], xx["MONx"][1][s], xs[s], 1 / 3))


def build(root) -> dict:
    """Все таблицы h22: строки по вариантам, условия, ряды-участники; нет шага обучения с текущим ключом — отказ."""
    log: list = []
    e, S, n_s = H.world(root, log)
    D = e.D
    xx = {}
    for nm in ("F3x", "MONx"):
        fr, _ = HS.load_member(nm, root)
        xs = {s: E.align(D, fr[s]) for s in SEEDS}
        xx[nm] = (E.geo(list(xs.values())), xs)
    S["ENS.Kx"] = H.layered(e, H.gmix(xx["F3x"][0], xx["MONx"][0], 0.5))
    for s in SEEDS:
        S[f"ENS.Kx.{s}"] = H.layered(e, H.gmix(xx["F3x"][1][s], xx["MONx"][1][s], 0.5))
    for nm in ("F3x", "MONx"):
        H.add(e, S, n_s, nm, xx[nm][0], xx[nm][1], "solo")
    rows = [{"id": "ENS.K (воспроизведение)", "карточка": "база", "M17": E.own_m17(D, S["ENS.K"]), "итог": "база"}]
    r, verd = H.judge(e, S, "ENS.Kx", "ENS.Kx (F3x × MONx ½, база с исключением пар IRAO)", "исключение", None, None)
    rows, verds, ser = rows + [r], list(verd), {}
    for v in VARS:
        x, xs = series(e, root, v)
        ser[v] = x
        H.add(e, S, n_s, v, x, xs, "solo")
        H.add(e, S, n_s, v, x, xs, "member")
        add_x(e, S, xx, v, x, xs)
    for v in VARS:
        for kind in ("solo", "member"):
            ctl = [f"{CTL[v]}.{kind}"] if v in CTL else None
            analog = "F3x.solo" if kind == "solo" else "ENS.Kx"
            r, vr = H.judge(e, S, f"{v}.{kind}", f"{v} {'сама' if kind == 'solo' else 'членом'} ({NOTE[v]})", v, ctl, analog)
            if v == "S0-0":
                r["итог"] = "с утечкой, не кандидат"
            rows, verds = rows + [r], verds + vr
        ctl = [f"{CTL[v]}.solo"] if v in CTL else None  # критерий карточек S0-*: «сам по себе» — R2 к F3 с исключением (под теми же слоями)
        r, vr = H.judge(e, S, f"{v}.solo", f"{v} сама против F3x сама (критерий карточки)", v + "f", ctl, None, "F3x.solo")
        if v == "S0-0":
            r["итог"] = "с утечкой, не кандидат"
        rows, verds = rows + [r], verds + vr
        for kind, an in (("solo", "F3x.solo"), ("memx", None)):  # таблица Кx (DOPOLNENIE разд. 1): база ENS.Kx, контроль S0-2 той же строки
            ctl = [f"{CTL[v]}.{kind}"] if v in CTL else None
            lab = f"{v} сама против ENS.Kx" if kind == "solo" else f"{v} членом (F3x, MONx, {v}) против ENS.Kx"
            r, vr = H.judge(e, S, f"{v}.{kind}", lab, v + "x", ctl, an, "ENS.Kx")
            if v == "S0-0":
                r["итог"] = "с утечкой, не кандидат"
            rows, verds = rows + [r], verds + vr
    leak = {f"{k}": WV.met(D, S, "S0-1.solo", "S0-0.solo", seeds=False)["gain_pct"] if k == "solo" else WV.met(D, S, "S0-1.member", "S0-0.member", seeds=False)["gain_pct"] for k in ("solo", "member")}
    return {"rows": pd.DataFrame(rows), "verdict": pd.DataFrame(verds), "leak_gain_pct": leak, "S": S, "e": e, "series": ser, "raw": raw_table(D, ser, xx, n_s, root)}


def raw_table(D: pd.DataFrame, ser: dict, xx: dict, n_s: dict, root) -> pd.DataFrame:
    """Сырые ряды dev (до слоёв): М17 за dev и по годам — геометрическое среднее зёрен и каждое зерно; для сравнения F3 / MON (сохранённые), F3x / MONx. Это справка о «сыром» уровне (печатный ряд — в S0_PDELENIE)."""
    from models_v2.gl3v.lgbm_s0 import pdel
    cols = {"F3 (сохранённый, 3 зерна)": D["f3"].to_numpy(float), "MON (сохранённый, 3 зерна)": D["mon"].to_numpy(float), "F3x (с исключением)": xx["F3x"][0], "MONx (с исключением)": xx["MONx"][0]}
    for v in VARS:
        frames, _ = fit.load(root, v, 22, "P")
        cols[f"{v} (3 зерна)"] = ser[v]
        cols.update({f"{v} зерно {s}": E.align(D, frames[s]) for s in SEEDS})
    rows = [{"ряд": k, "M17 dev": pdel.m17_year(D, f), **{str(y): pdel.m17_year(D, f, y) for y in fit.YEARS}} for k, f in cols.items()]
    return pd.DataFrame(rows)


def main(mode: str, o: dict, repo) -> int:
    root = o["root"]
    if mode == "--known":
        k = known(root)
        for a, b in k.items():
            print(a, b)
        return 0 if all(v["совпало"] for v in k.values()) else 1
    if mode == "--status":
        for v in VARS:
            for h in (22, 5):
                n = len(list(Path(fit.OUT).glob(f"{v}.h{h}.{'P' if h == 22 else 'G'}.*.json")))
                print(f"{v} h{h}: готово шагов (json) {n}")
        return 0
    if mode == "--known-h5" or o["score"] == 5:
        from models_v2.gl3v.lgbm_s0 import score5
        return score5.main(mode, o, repo)
    if o["score"] != 22:
        print("отказ: счёт h1 в этом листе не реализован (справочно, необязателен)")
        return 2
    from models_v2.gl3v.lgbm_s0 import pdel
    R = build(root)
    DOC.mkdir(parents=True, exist_ok=True)
    R["rows"].to_csv(DOC / "S0_DEV_H22.csv", index=False, float_format="%.6f")
    R["verdict"].to_csv(DOC / "S0_USLOVIYA_H22.csv", index=False)
    pt = pdel.table(root, R["e"].D)
    pt.to_csv(DOC / "S0_PDELENIE.csv", index=False, float_format="%.6f")
    R["raw"].to_csv(DOC / "S0_SYROJ_H22.csv", index=False, float_format="%.6f")
    print(R["raw"].to_string())
    print(R["rows"].to_string())
    print("утечка: S0-0 против S0-1, эффект %:", R["leak_gain_pct"])
    print(pt.to_string())
    return 0
