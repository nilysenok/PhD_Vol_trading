"""Таблица TIK: по тикерам на опоре (вид `O`) — «сама» и «½ + ½ в ln с действующей общей», слои версии горизонта, сравнение с действующей. Только dev, файлов рядов не пишет (кроме TIK.csv / TIK.md).

h22: слои `lgbm_h22n.ens.layered` (срез → пол → потолок → календарь PIT), база ENS.K (0,434424); смесь ½ ln x + ½ ln ENS.pre = `ens3(F3, MON, x, 0,5)`.
h5: КЛ1 → срез (`lgbm_h5b.judge.staged_frames`), база H5-7.SREZ (0,361472) из рядов GF175 B0; смесь √(f_B0 · f_x) = `lgbm_h5c.rows.ens_raw`.
Знак «к действующей»: плюс — лучше (М17 ниже). «Без 2020» — тот же эффект на строках, где дата прогноза не в 2020 году.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_nhtik import inputs, rjady

DOC = Path(__file__).resolve().parents[3] / "docs/plany/lgbm/nh/tik"


def rows22(root) -> list:
    from models_v2.gl3v.lgbm_h22c import verd as W
    from models_v2.gl3v.lgbm_h22n import ens
    from models_v2.gl3v.lgbm_h22t import mir_t, ocenka_t as O22, reglam as rg
    e, _f, S = mir_t.build_env(root, [])
    D = e.D
    f3, mon = D["f3"].to_numpy(), D["mon"].to_numpy()
    f3s, mons = {s: D[f"n{s}"].to_numpy() for s in rg.SEEDS}, {s: D[f"m{s}"].to_numpy() for s in rg.SEEDS}
    _, _, ds = inputs.world22(root)
    frames, _ = rjady.load(22, ds, rjady.code_sha())
    xs, x = O22.geo_frames(D, frames)
    no20 = ens.masks(D)["no2020"]
    out = []
    for lab, pre, pre_s in (("сама", x, xs), ("½ + ½", ens.ens3(f3, mon, x, 0.5), {s: ens.ens3(f3s[s], mons[s], xs[s], 0.5) for s in rg.SEEDS})):
        O22.add(e, S, f"T22.{lab}", pre, pre_s)
        m = W.met(D, S, "ENS.ALL", f"T22.{lab}.ALL")
        out.append({"h": 22, "вид": lab, "М17": m["m17_cand"], "база": m["m17_base"], "к действующей, %": m["gain_pct"], "бумаг лучше": int(m["tickers_better"]),
                    "без 2020, %": e.sub_eff(S[f"T22.{lab}.ALL"], S["ENS.ALL"], no20)})
    return out


def rows5(root) -> list:
    from models_v2.gl3v.lgbm_h5b import judge
    from models_v2.gl3v.lgbm_h5c import fit as h5fit, rows as h5rows, spec as h5spec
    paths = h5spec.mk_paths(root)
    P, A = judge.base_world(paths, [])
    base_raw = h5fit.load_raw("B0", paths)[0]
    base = h5rows.frames(base_raw, P, A)
    _, _, ds = inputs.world5(root)
    cand_raw = list(rjady.load(5, ds, rjady.code_sha())[0].values())
    Lb = judge.losses(base, "F")
    out = []
    for lab, raw in (("сама", cand_raw), ("½ + ½", h5rows.ens_raw(base_raw, cand_raw))):
        cand = h5rows.frames(raw, P, A)
        Lc, Lb_ = judge.losses(cand, "G"), judge.losses(base, "G")
        b, c = judge.seed_pairs(base, cand)
        m = judge.metrics(b, c)
        n20 = (Lc["date"].dt.year != 2020).to_numpy()
        tb, tc = Lb_.groupby("ticker")["L"].mean(), Lc.groupby("ticker")["L"].mean()
        out.append({"h": 5, "вид": lab, "М17": judge.m17(Lc), "база": judge.m17(Lb_), "к действующей, %": judge.eff(judge.m17(Lc), judge.m17(Lb_)), "бумаг лучше": int((tc < tb).sum()),
                    "без 2020, %": judge.eff(judge.m17(Lc[n20]), judge.m17(Lb_[n20])), "М17 до слоёв (КЛ1)": judge.m17(judge.losses(cand, "F")), "М17 база КЛ1": judge.m17(Lb), "бумаг лучше (метрики)": m["бумаг лучше из 17"]})
    return out


def har_rows(base: dict) -> list:
    """Справка: сама опора (новая HAR-J, без деревьев) — М17 dev строгого окна (чтение Б: t⁺ ≤ 31.12.2021) и «к действующей», %. Деревьев нет, слоёв нет."""
    from models_v2.gl3v.lgbm_nhc import chtenie
    from models_v2.gl3v.lgbm_nhtik import opora
    out = []
    for h in sorted(base):
        m = chtenie.m17(opora.read(h).dropna(subset=["f"]), "B", "dev")["m17"]
        out.append({"h": h, "вид": "HAR-J", "М17": m, "база": base[h], "к действующей, %": 100.0 * (1.0 - m / base[h]), "бумаг лучше": -1, "без 2020, %": float("nan")})
    return out


def table(o: dict) -> int:
    rows = rows22(o["root"]) + rows5(o["root"])
    try:
        from models_v2.gl3v.lgbm_nhtik import h1
        rows += h1.rows1(o["root"])
    except SystemExit as e:  # ряд h1 ещё не готов: строки h1 не пишутся, причина — в выводе
        print(f"h1 в таблицу не включён: {e}")
    rows += har_rows({r["h"]: r["база"] for r in rows})
    df = pd.DataFrame(rows)
    DOC.mkdir(parents=True, exist_ok=True)
    df.to_csv(DOC / "TIK.csv", index=False, float_format="%.6f")
    (DOC / "TIK.md").write_text(md(df))
    print(md(df))
    return 0


def md(df: pd.DataFrame) -> str:
    """Таблица ≤ 60 знаков: горизонт / версия / М17 / к действующей % / бумаг лучше / без 2020 %."""
    names = {22: "h22 ENS.K 0,4344", 5: "h5 SREZ 0,3615", 1: "h1 OBA 0,2678"}
    lines = ["| h | вид    |  М17  | к дейст. % | бумаг | без 2020 % |", "|---|--------|-------|-----------|-------|-----------|"]
    for _, r in df.iterrows():
        nb = f"{int(r['бумаг лучше']):>2}/17" if r["бумаг лучше"] >= 0 else "  —  "
        n20 = f"{r['без 2020, %']:+9.2f}" if r["без 2020, %"] == r["без 2020, %"] else "        —"
        lines.append(f"| {int(r['h']):>2}| {r['вид']:<6} | {r['М17']:.4f} | {r['к действующей, %']:+9.2f} | {nb} | {n20} |")
    lines.append("")
    lines += [f"база: {v}" for v in names.values() if any(df["h"] == int(v.split()[0][1:]))]
    lines += ["плюс — лучше действующей; dev 2017–2021, зёрна 42–44;", "потолок: одна выборка, без честной половины.", "HAR-J: сама опора, без деревьев и без слоёв (справка);",
              "сама / ½ + ½: деревья по бумагам + слои версии."]
    return "\n".join(lines) + "\n"
