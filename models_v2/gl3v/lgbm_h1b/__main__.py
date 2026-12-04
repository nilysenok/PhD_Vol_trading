"""Лист В3-H1B: CLI. Неизвестная команда или флаг — отказ (rc 2) до любой записи; `--check*` ничего не обучают и не пишут.

  train <REPRO|VOLTR|BOTHTR> <42|43|44> | control <0..19> | batch <repro|tr|ctrl-rng> [--part i/n]
  table [--repro] | journal | --check | --check-bounds        общие флаги: --data-root P, --threads N (≤ 3)
Только dev: шаги 2017–2021; full не считается и не читается.
"""
from __future__ import annotations

import sys
from pathlib import Path

from models_v2.gl3v.lgbm_h1a import guard

USAGE = __doc__
DOC = Path(__file__).resolve().parents[3] / "docs/plany/lgbm/rezultat/H1B"
FLAGS = ("--check", "--check-bounds", "--repro")


def split_flags(a: list):
    """-> (аргументы без общих флагов, data-root, потоки, часть) или None при неизвестном/неполном флаге."""
    ext, thr, part, rest, flags, i = guard.EXT, 3, (0, 1), [], [], 0
    while i < len(a):
        if a[i] in ("--data-root", "--threads", "--part") and i + 1 < len(a):
            v = a[i + 1]
            if a[i] == "--data-root":
                ext = Path(v)
            elif a[i] == "--threads" and v.isdigit() and 1 <= int(v) <= 3:
                thr = int(v)
            elif a[i] == "--part" and v.count("/") == 1 and all(x.isdigit() for x in v.split("/")) and int(v.split("/")[0]) < int(v.split("/")[1]):
                part = tuple(int(x) for x in v.split("/"))
            else:
                return None
            i += 2
        elif a[i].startswith("--") and a[i] not in FLAGS:
            return None
        else:
            (flags if a[i].startswith("--") else rest).append(a[i])
            i += 1
    return rest, flags, ext, thr, part


def table_cmd(repro_only: bool, ext: Path) -> int:
    from models_v2.gl3v.lgbm_h1b import render, tables
    if repro_only:
        c = tables.repro(ext)
        print(f"G3: М17 dev T3c10.TR (КЛ1) своим проходом {c['m17_kl1']:.10f}; записано {c['m17_saved_kl1']:.10f}; |Δ| = {c['diff']['KL1']:.2e}; выбор (24) {c['pick']}; "
              f"max |Δ ln f| {c['max_dln_f']:.1e}, ES {c['max_dln_fes']:.1e}; {'OK' if c['ok'] else 'НЕ СОШЛОСЬ'}")
        return 0 if c["ok"] else 1
    import pandas as pd
    from models_v2.gl3v.lgbm_h1a import feats
    from models_v2.gl3v.lgbm_h1b import check, run
    res = tables.build(ext)
    meta = {"code": run.code_sha(), "features": feats.frame_sha(pd.read_parquet(run.FEAT))}
    text = render.md(res, meta, journal_text(check))
    DOC.mkdir(parents=True, exist_ok=True)
    render.write_once(DOC / "H1B_DEV.md", text)
    render.write_once(DOC / "H1B_DEV.csv", render.table(res).to_csv(index=False))
    render.write_once(DOC / "H1B_CTRL.csv", render.ctrl_table(res).to_csv(index=False))
    render.write_once(DOC / "H1B_CAL.csv", render.cal_table(res).to_csv(index=False))
    print(text)
    return 0


def journal_text(check) -> str:
    g = check.journal_counts()
    return "\n".join(["| группа | обучений (шагов) |", "|---|---|"] + [f"| {k} | {int(v)} |" for k, v in g.items()] + [f"| всего | {int(g.sum())} |"])


def train_one(cfg, seed, names, kind, lag, ext, thr) -> None:
    from models_v2.gl3v.lgbm_h1b import run
    print(f"{cfg} s{seed}: {run.run_series(cfg, seed, names, kind, lag=lag, threads=thr, ext=ext)}", flush=True)


def main(a: list) -> int:
    sf = split_flags(a)
    if sf is None:
        print(USAGE)
        return 2
    r, fl, ext, thr, part = sf
    from models_v2.gl3v.lgbm_h1b import check, run
    if fl and not (r == ["table"] and fl == ["--repro"]) and not (r == [] and len(fl) == 1 and fl[0] in ("--check", "--check-bounds")):
        print(USAGE)
        return 2
    if r and r[0] == "train" and len(r) == 3 and r[1] in run.TR_CFG and r[2].isdigit() and int(r[2]) in run.SEEDS:
        train_one(r[1], int(r[2]), run.TR_CFG[r[1]], "tr", None, ext, thr)
    elif r and r[0] == "control" and len(r) == 2 and r[1].isdigit() and int(r[1]) < 20:
        for j in [x for x in run.jobs("ctrl-rng") if x[0] == run.ctrl_cfg(int(r[1]))]:
            train_one(*j[:3], j[3], j[4], ext, thr)
    elif r and r[0] == "batch" and len(r) == 2 and r[1] in ("repro", "tr", "ctrl-rng"):
        for j in run.jobs(r[1])[part[0]::part[1]]:
            train_one(*j[:3], j[3], j[4], ext, thr)
    elif r == ["table"]:
        return table_cmd("--repro" in fl, ext)
    elif r == ["journal"]:
        return check.journal_cmd()
    elif r == [] and fl == ["--check"]:
        return check.run_check(ext)
    elif r == [] and fl == ["--check-bounds"]:
        return check.bounds()
    else:
        print(USAGE)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
