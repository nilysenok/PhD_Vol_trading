"""Проверки листа (гейты GATES.md) и режимы CLI, кроме обучения: --known, --check-judge, --judge, --check, --t19, --check-t19, --check-order, --check-guard, --check-reads. Ничего не пишут, кроме --judge."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import judge, panel, spec, t19, tables, train

BANNED = ("_add_", "full", "FULL", "vorota", "VOROTA", "itog", "srav", "proverka", "fwd", "OTL", "PROTOKOL_OTLOZH", ".env", "ZHURNAL", "T3-FULL")
REG_IDS = {"H5-18": "H5-18.md", "H5-19": "H5-19.md", "PORYADOK": "PORYADOK.md", "RAZVEDKA": "RAZVEDKA.md"}


def order_problems(doc: Path = spec.DOC, out: Path = spec.OUT) -> list:
    """sha256 файлов регистрации = REGISTR.md; время регистрации раньше mtime любого файла обучения."""
    text, bad = (Path(doc) / "REGISTR.md").read_text(), []
    t = re.search(r"\| (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) MSK", text)
    reg = pd.Timestamp(t.group(1), tz="Europe/Moscow").timestamp()
    for cid, fn in REG_IDS.items():
        m = re.search(rf"\| {re.escape(cid)} \|[^|]*\| ([0-9a-f]{{64}}) \|", text)
        if m is None or hashlib.sha256((Path(doc) / fn).read_bytes()).hexdigest() != m.group(1):
            bad.append(f"{fn}: изменён после регистрации или не зарегистрирован")
    files = [p for p in Path(out).glob("*.h5.s*.a*.*") if p.suffix in (".parquet", ".json")] if Path(out).exists() else []
    bad += [f"{p.name}: записан раньше регистрации" for p in files if p.stat().st_mtime - 1.0 < reg]
    return bad


def guard_problems() -> list:
    """Отказ на строке t⁺ 2022-01-03 (панель пар); мутант проверки (граница сдвинута) пропускает — значит, проверка живая."""
    bad = []
    pr = pd.DataFrame({"date": [pd.Timestamp("2021-12-30")], "tp": [pd.Timestamp("2022-01-03")]})
    try:
        panel.guard(pr)
        bad.append("guard не отказал на t⁺ 2022-01-03")
    except SystemExit:
        pass
    ok = pd.DataFrame({"date": [pd.Timestamp("2021-12-23")], "tp": [pd.Timestamp("2021-12-30")]})
    try:
        panel.guard(ok)
    except SystemExit:
        bad.append("guard отказал на допустимой строке")
    return bad


def reads_problems(log: list) -> list:
    bad = [f"запрещённое имя в чтении: {r['file']}" for r in log if any(b in Path(r["file"]).name for b in BANNED)]
    return bad + [f"неразрешённый файл: {r['file']}" for r in log if not re.search(r"features_all|features_pit_v3|GF175_dev_s|GF175\.t19\.s|h5b/", r["file"])]


def known(paths: spec.Paths) -> int:
    """Известный ответ GF175 (PORYADOK разд. 2): сырой f против сохранённых dev-рядов, М17 GF175 и H5-7."""
    log: list = []
    P, A = judge.base_world(paths, log)
    raw, _ = train.load_config("B0", paths)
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


def judge_known(paths: spec.Paths) -> int:
    """Судья на GF175 → H5-7 даёт числа круга 2 (допуск 0,005 п. п.)."""
    P, A = judge.base_world(paths, [])
    fr = judge.staged_frames(train.load_config("B0", paths)[0], P, A)
    m = judge.metrics(fr, fr)
    bad = [k for k, v in spec.JUDGE_REF.items() if (m[k] != v if isinstance(v, int) else abs(m[k] - v) > 0.005)]
    bad += [f"год {y}" for y, v in zip(spec.YEARS, spec.JUDGE_YEARS) if abs(m[f"год {y}, %"] - v) > 0.005]
    bad += [f"зерно {s}" for s, v in zip(spec.SEEDS, spec.JUDGE_SEEDS) if abs(m[f"зерно {s}, %"] - v) > 0.005]
    bad += [] if abs(m["p DM"] - spec.JUDGE_P) <= 5e-5 else ["p DM"]
    print("judge:", f"эффект {m['эффект dev, %']:.3f} %, лет {m['лет лучше из 5']}, бумаг {m['бумаг лучше из 17']}, p DM {m['p DM']:.4f}, без хвоста {m['эффект без хвоста 2019, %']:.2f}, без MTLR {m['эффект без MTLR, %']:.2f}", "расхождения:", bad or "нет")
    print("judge: OK" if not bad else "judge: РАСХОЖДЕНИЕ")
    return 0 if not bad else 1


def run(mode: str, arg, paths: spec.Paths) -> int:
    if mode == "--known":
        return known(paths)
    if mode == "--check-judge":
        return judge_known(paths)
    if mode == "--check-order":
        bad = order_problems()
        print("order: OK" if not bad else f"order: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    if mode == "--check-guard":
        bad = guard_problems()
        _, pr, _, _ = train.world(paths)
        print(f"guard: max t⁺ в парах {pr['tp'].max().date()}, max дата {pr['date'].max().date()}")
        print("guard: OK" if not bad else f"guard: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    if mode == "--check-reads":
        log: list = []
        train.world(paths, log)
        T = tables.build(paths)
        allr = pd.concat([pd.DataFrame(log), T["reads"]]).drop_duplicates()
        bad = reads_problems(allr.to_dict("records"))
        print(f"reads: чтений {len(allr)}; " + ("OK" if not bad else f"РАСХОЖДЕНИЕ {bad}"))
        return 1 if bad else 0
    if mode in ("--judge", "--check"):
        T = tables.build(paths)
        print(T["stupeni"][["ступень", "эффект dev, %", "лет лучше из 5", "худший год, %", "бумаг лучше из 17", "p DM", "эффект без хвоста 2019, %", "эффект без MTLR, %", "вердикт"]].to_string())
        print(T["kontroli"].to_string())
        if mode == "--judge":
            print("write:", *[p.name for p in tables.write(T)])
            return 0
        bad = tables.check(T)
        print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    log = []
    P, A = judge.base_world(paths, log)
    if mode == "--check-t19":
        ok, line = t19.check_known(train.load_config("B0", paths)[0], P, A, paths, log)
        print("t19:", line)
        try:
            t19.run_stage("H5-18", False, [], P, A)
            ok = False
        except SystemExit:
            pass
        print("t19: OK" if ok else "t19: РАСХОЖДЕНИЕ")
        return 0 if ok else 1
    r = t19.run_stage(arg, tables.accepted(arg), train.load_config(arg, paths)[0], P, A)  # --t19 STAGE
    print(f"t19 {arg}: {r}")
    return 0
