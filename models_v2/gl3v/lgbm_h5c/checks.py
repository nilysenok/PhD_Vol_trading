"""Проверки листа (гейты GATES.md) и режимы CLI, кроме обучения. Ничего не пишут, кроме --judge, --nan и --t19."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import checks as C5, judge, t19 as T19
from models_v2.gl3v.lgbm_h5c import fit, inputs, rows, spec, tables

REG_IDS = {"H5-20": "H5-20.md", "H5-21": "H5-21.md", "H5-22": "H5-22.md", "H5-23": "H5-23.md", "PORYADOK": "PORYADOK.md", "RAZVEDKA": "RAZVEDKA.md"}
ALLOWED = r"features_all|features_pit_v3|GF175_dev_s|GF175\.t19\.s|h5c/|FEATURES\.parquet|PARY\.csv"


def order_problems(doc: Path = spec.DOC, out: Path = spec.OUT) -> list:
    """sha256 файлов регистрации = REGISTR.md; время регистрации раньше mtime любого файла обучения."""
    text, bad = (Path(doc) / "REGISTR.md").read_text(), []
    reg = pd.Timestamp(re.search(r"\| (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) MSK", text).group(1), tz="Europe/Moscow").timestamp()
    for cid, fn in REG_IDS.items():
        m = re.search(rf"\| {re.escape(cid)} \|[^|]*\| ([0-9a-f]{{64}}) \|", text)
        if m is None or hashlib.sha256((Path(doc) / fn).read_bytes()).hexdigest() != m.group(1):
            bad.append(f"{fn}: изменён после регистрации или не зарегистрирован")
    files = [p for p in Path(out).glob("*.h5.s*.a*.*") if p.suffix in (".parquet", ".json")] if Path(out).exists() else []
    return bad + [f"{p.name}: записан раньше регистрации" for p in files if p.stat().st_mtime - 1.0 < reg]


def guard_problems(F: pd.DataFrame) -> list:
    """Отказ на t⁺ 2022-01-03 (`lgbm_h5b`), таблица признаков h1 не позже границы dev."""
    bad = C5.guard_problems()
    return bad + ([f"таблица признаков: дата {F['date'].max().date()} позже границы dev"] if F["date"].max() > spec.CUT else [])


def reads_problems(log: list) -> list:
    bad = [f"запрещённое имя в чтении: {r['file']}" for r in log if any(b in Path(r["file"]).name for b in C5.BANNED)]
    return bad + [f"неразрешённый файл: {r['file']}" for r in log if not re.search(ALLOWED, r["file"])]


def known(paths) -> int:
    """Первая строка счёта: B0 (свои обучения) против сохранённых dev-рядов GF175; М17 dev GF175 и H5-7.SREZ."""
    log: list = []
    P, A = judge.base_world(paths, log)
    raw, _ = fit.load_raw("B0", paths)
    worst = 0.0
    for s, d in zip(spec.SEEDS, raw):
        sv = pd.read_parquet(paths.series(s), columns=["date", "ticker", "f"])
        sv["date"] = pd.to_datetime(sv["date"])
        m = d.merge(sv, on=["date", "ticker"], how="left", suffixes=("", "_s"))
        dd = float("inf") if m["f_s"].isna().any() else float(np.abs(np.log(m["f"]) - np.log(m["f_s"])).max())
        print(f"known: зерно {s}: строк {len(d)}, max |Δ ln f| = {dd}")
        worst = max(worst, dd)
    fr = judge.staged_frames(raw, P, A)
    from models_v2.gl3v.lgbm_h5a import score
    mb, mv = score.m17_frames(fr, "F"), score.m17_frames(fr, "G")
    print(f"known: М17 dev GF175 {mb:.10f} (ref {spec.REF_DEV_BASE:.10f}); H5-7 {mv:.6f} (ref {spec.REF_DEV})")
    ok = worst <= spec.LNF_TOL and abs(mb - spec.REF_DEV_BASE) <= spec.M17_TOL and abs(mv - spec.REF_DEV) <= spec.M17_TOL
    print("known: DONE" if ok else "known: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def judge_known(paths) -> int:
    """Судья на B0 → H5-7 даёт числа круга 2 (допуск 0,005 п. п.)."""
    P, A = judge.base_world(paths, [])
    fr = judge.staged_frames(fit.load_raw("B0", paths)[0], P, A)
    m, S = judge.metrics(fr, fr), spec.S5
    bad = [k for k, v in S.JUDGE_REF.items() if (m[k] != v if isinstance(v, int) else abs(m[k] - v) > 0.005)]
    bad += [f"год {y}" for y, v in zip(spec.YEARS, S.JUDGE_YEARS) if abs(m[f"год {y}, %"] - v) > 0.005]
    bad += [f"зерно {s}" for s, v in zip(spec.SEEDS, S.JUDGE_SEEDS) if abs(m[f"зерно {s}, %"] - v) > 0.005]
    bad += [] if abs(m["p DM"] - S.JUDGE_P) <= 5e-5 else ["p DM"]
    print("judge:", f"эффект {m['эффект dev, %']:.3f} %, лет {m['лет лучше из 5']}, бумаг {m['бумаг лучше из 17']}, p DM {m['p DM']:.4f}", "расхождения:", bad or "нет")
    print("judge: OK" if not bad else "judge: РАСХОЖДЕНИЕ")
    return 0 if not bad else 1


def defect(paths) -> int:
    """23 пары IRAO найдены, до 2017 года, сняты с обучения B0X на каждом якоре (B0 — не сняты); строка «база с исключением»."""
    w = inputs.world(paths)
    mask = inputs.defect_mask(w.pr)
    n0 = [m["n_excluded"] for m in fit.load_raw("B0", paths)[1]]
    nx = [m["n_excluded"] for m in fit.load_raw("B0X", paths)[1]]
    ok = int(mask.sum()) == spec.N_DEFECT and set(n0) == {0} and set(nx) == {spec.N_DEFECT}
    print(f"defect: пар в панели {int(mask.sum())}, max дата {w.pr.loc[mask, 'date'].max().date()}; снято с обучения: B0 {sorted(set(n0))}, B0X {sorted(set(nx))}")
    P, A = judge.base_world(paths, [])
    base, bx = rows.frames(fit.load_raw("B0", paths)[0], P, A), rows.frames(fit.load_raw("B0X", paths)[0], P, A)
    r = rows.reference(base, bx, "B0X")
    print(f"defect: B0X М17 dev КЛ1 {r['М17 dev КЛ1']:.10f}, срез {r['М17 dev срез']:.6f}, эффект к H5-7 {r['эффект к H5-7, %']:.3f} %, эффект КЛ1 к GF175 {r['эффект КЛ1 к GF175, %']:.3f} %")
    print("defect: OK" if ok else "defect: РАСХОЖДЕНИЕ")
    return 0 if ok else 1


def t19_accepted(paths) -> int:
    """Тест 2019 у принятых строк (по записанной STUPENI.csv); непринятые не считаются."""
    acc = tables.accepted_list()
    if not acc:
        print("t19: принятых строк нет — тест 2019 не считался")
        return 0
    P, A = judge.base_world(paths, [])
    res = []
    for stage, row in acc:
        r = T19.run_stage(stage, True, rows.raw_row(stage, row, paths), P, A)
        print(f"t19 {stage} / {row}: {r}")
        res.append({"ступень": stage, "строка": row, **r})
    pd.DataFrame(res).to_csv(Path(spec.TABLES) / "T19.csv", index=False, float_format=tables.FMT)
    return 0


def check_t19(paths) -> int:
    log: list = []
    P, A = judge.base_world(paths, log)
    ok, line = T19.check_known(fit.load_raw("B0", paths)[0], P, A, paths, log)
    print("t19:", line)
    try:
        T19.run_stage("H5-20", False, [], P, A)
        ok = False
    except SystemExit:
        pass
    print("t19: OK" if ok else "t19: РАСХОЖДЕНИЕ")
    return 0 if ok else 1


def run(mode: str, arg, paths) -> int:
    if mode == "--known":
        return known(paths)
    if mode == "--check-judge":
        return judge_known(paths)
    if mode == "--check-defect":
        return defect(paths)
    if mode == "--check-t19":
        return check_t19(paths)
    if mode == "--t19":
        return t19_accepted(paths)
    if mode == "--check-order":
        bad = order_problems()
        print("order: OK" if not bad else f"order: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    if mode == "--check-guard":
        w = inputs.world(paths)
        bad = guard_problems(w.F)
        print(f"guard: max t⁺ в парах {w.pr['tp'].max().date()}, max дата {w.pr['date'].max().date()}, таблица признаков до {w.F['date'].max().date()}")
        print("guard: OK" if not bad else f"guard: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    if mode == "--nan":
        w = inputs.world(paths)
        T = tables.nan_table(w.pr, w.F)
        print(T.to_string())
        Path(spec.TABLES).mkdir(parents=True, exist_ok=True)
        (Path(spec.TABLES) / "NAN_PRIZNAKI.csv").write_text(T.to_csv(index=False, float_format=tables.FMT))
        print("nan: OK")
        return 0
    T = tables.build(paths)
    if mode == "--check-reads":
        bad = reads_problems(T["reads"].to_dict("records"))
        print(f"reads: чтений {len(T['reads'])}; " + ("OK" if not bad else f"РАСХОЖДЕНИЕ {bad}"))
        return 1 if bad else 0
    cols = ["ступень", "строка", "эффект dev, %", "лет лучше из 5", "худший год, %", "бумаг лучше из 17", "p DM", "эффект без хвоста 2019, %", "эффект без MTLR, %", "вердикт"]
    print(T["stupeni"][cols].to_string())
    print(T["kontroli"].to_string())
    print(T["bazy"].to_string())
    if mode == "--judge":
        print("write:", *[p.name for p in tables.write(T)])
        return 0
    bad = tables.check(T)
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0
