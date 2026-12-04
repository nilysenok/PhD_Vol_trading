"""Остальные команды CLI: features, table, journal, проверки. Неизвестное — rc 2 (до записи)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h1a import check, feats, guard, metrics, render, report, walk

DOC = walk.ROOT / "docs/plany/lgbm/rezultat/H1A"
EXPECT = {"BASE": 3, "VOL": 3, "RNG": 3, "BOTH": 3, "CVOL": 20, "CBOTH": 20}  # рядов; обучений на ряд — 5


def features_cmd(cross: bool, ext: Path) -> int:
    F = feats.build(ext)
    print("признаки записаны/сверены:", feats.write_once(F, walk.OUT / "FEATURES.parquet")[:16], F.shape)
    if not cross:
        return 0
    W = pd.read_parquet(ext / "data/regen/gl3v/T4/C1_m10_tables.r2.parquet", columns=["date", "ticker", "xD"],
                        filters=[("date", "<", guard.DEV_END)])
    m = F.merge(W, on=["date", "ticker"], how="inner")
    import numpy as np
    d = float(np.abs(m["lx"] - np.log(m["xD"])).max())
    print(f"сверка со складом C1_m10_tables.r2: общих дней {len(m)}, max |ln xD − lx| = {d:.1e}, расхождение NaN: {int((m['lx'].isna() != m['xD'].isna()).sum())}")
    return 0 if d <= 1e-9 else 1


def journal_cmd() -> int:
    p = walk.OUT / "JOURNAL.csv"
    if not p.exists():
        print("журнала нет")
        return 1
    j = pd.read_csv(p)
    j["group"] = j["cfg"].str.replace(r"\d+$", "", regex=True)
    g = j.groupby("group")["n_trainings"].sum()
    print(g.to_string(), f"\nвсего обучений: {int(g.sum())}; ожидается 15 × 4 + 100 × 2 = 260")
    print(f"суммарное время {j['wall_s'].sum():.0f} с; на обучение {j['wall_s'].sum() / g.sum():.1f} с")
    return 0 if int(g.sum()) == 260 and all(int(g.get(k, 0)) == 5 * v for k, v in EXPECT.items()) else 1


def journal_text() -> str:
    j = pd.read_csv(walk.OUT / "JOURNAL.csv")
    j["group"] = j["cfg"].str.replace(r"\d+$", "", regex=True)
    g = j.groupby("group").agg(рядов=("cfg", "size"), обучений=("n_trainings", "sum"), секунд=("wall_s", "sum"))
    lines = ["| конфигурация | рядов | обучений | секунд |", "|---|---|---|---|"]
    lines += [f"| {k} | {int(r['рядов'])} | {int(r['обучений'])} | {r['секунд']:.0f} |" for k, r in g.iterrows()]
    n, s = int(g["обучений"].sum()), float(g["секунд"].sum())
    return "\n".join(lines + [f"| всего | {int(g['рядов'].sum())} | {n} | {s:.0f} |", "", f"Среднее время одного обучения (шаг, 3 потока): {s / n:.1f} с."])


def table_cmd(base_only: bool, ext: Path) -> int:
    if base_only:
        c = report.base_check(ext)
        print(f"G3: М17 dev своим проходом {c['m17_mine']:.6f}; сохранённый F2f {c['m17_saved']:.6f}; |Δ к 0,278139| = {c['diff_to_task']:.2e}; max |Δ ln f| = {c['max_dln_f']:.1e}; {'OK' if c['ok'] else 'НЕ СОШЛОСЬ'}")
        return 0 if c["ok"] else 1
    res = report.build(ext)
    F = pd.read_parquet(walk.OUT / "FEATURES.parquet")
    meta = {"code": walk.code_sha(), "features": feats.frame_sha(F)}
    DOC.mkdir(parents=True, exist_ok=True)
    render.write_once(DOC / "H1A_DEV.md", render.md(res, meta, journal_text()))
    render.write_once(DOC / "H1A_DEV.csv", render.tables(res).to_csv(index=False))
    render.write_once(DOC / "H1A_CTRL.csv", render.ctrl_table(res).to_csv(index=False))
    print(render.md(res, meta, journal_text()))
    return 0


def dispatch(a: list, r: list, ext: Path) -> int:
    if r == ["--check"]:
        return check.run(ext)
    if r == ["--check-bounds"]:
        return check.bounds()
    if r and r[0] == "features" and set(r[1:]) <= {"--crosscheck"}:
        return features_cmd("--crosscheck" in r, ext)
    if r and r[0] == "table" and set(r[1:]) <= {"--base-only"}:
        return table_cmd("--base-only" in r, ext)
    if r == ["journal"]:
        return journal_cmd()
    print(__import__("models_v2.gl3v.lgbm_h1a.__main__", fromlist=["USAGE"]).USAGE)
    return 2
