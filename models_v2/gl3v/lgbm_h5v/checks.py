"""Проверки листа (гейты GATES.md) и режимы CLI, кроме обучения. Пишут только --sdvig, --nan, --judge, --t19, --tail."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import checks as C5, judge, t19 as T19
from models_v2.gl3v.lgbm_h5v import ext, fit, sdvig, spec, tables

REG_IDS = {"H5-25": "H5-25.md", "H5-26": "H5-26.md", "PORYADOK": "PORYADOK.md", "RAZVEDKA": "RAZVEDKA.md"}
ALLOWED = r"features_all|features_pit_v3|GF175_dev_s|GF175\.t19\.s|h5v/|PARY\.csv|vneshnie/(iss_RVI|iss_IMOEX|cbr_usd|fred_VIXCLS|fred_OVXCLS|fred_DCOILBRENTEU)"
FMT = "%.6f"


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


def guard_problems(T: pd.DataFrame) -> list:
    """Отказ на t⁺ 2022-01-03 (`lgbm_h5b`), таблица внешних признаков не позже границы dev, предикат чтения внешних рядов отсекает строки после границы."""
    bad = C5.guard_problems()
    bad += [f"таблица внешних признаков: дата {T.index.max().date()} позже границы dev"] if T.index.max() > spec.CUT else []
    for name in spec.SERIES:
        s = ext.read_series(name)
        if s.index.max() > spec.CUT:
            bad.append(f"{name}: предикат чтения пропустил дату {s.index.max().date()}")
    return bad


def reads_problems(log: list) -> list:
    bad = [f"запрещённое имя в чтении: {r['file']}" for r in log if any(b in Path(r["file"]).name for b in C5.BANNED)]
    return bad + [f"неразрешённый файл: {r['file']}" for r in log if not re.search(ALLOWED, r["file"])]


def known(paths) -> int:
    """Первая строка счёта: B0 (свои обучения) против сохранённых dev-рядов GF175; М17 dev GF175 и H5-7.SREZ."""
    P, A = judge.base_world(paths, [])
    raw, _ = fit.load_raw("B0", paths)
    worst = 0.0
    for s, d in zip(spec.SEEDS, raw):
        sv = pd.read_parquet(paths.series(s), columns=["date", "ticker", "f"])
        sv["date"] = pd.to_datetime(sv["date"])
        m = d.merge(sv, on=["date", "ticker"], how="left", suffixes=("", "_s"))
        dd = float("inf") if m["f_s"].isna().any() else float(np.abs(np.log(m["f"]) - np.log(m["f_s"])).max())
        print(f"known: зерно {s}: строк {len(d)}, max |Δ ln f| = {dd}")
        worst = max(worst, dd)
    from models_v2.gl3v.lgbm_h5a import score
    fr = judge.staged_frames(raw, P, A)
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
    """23 пары IRAO найдены, до 2017 года; B0 их не снимает, B0X, H5-25X, H5-26X снимают; база с исключением воспроизводит 0,361482 (В15-H5X)."""
    w = fit.World(paths)
    n = {c: sorted({m["n_excluded"] for m in fit.load_raw(c, paths)[1]}) for c in ("B0", "B0X", "H5-25", "H5-25X", "H5-26X")}
    print(f"defect: пар в панели {int(w.mask.sum())}, max дата {w.pr.loc[w.mask, 'date'].max().date()}; снято с обучения: {n}")
    P, A = judge.base_world(paths, [])
    bx = judge.staged_frames(fit.load_raw("B0X", paths)[0], P, A)
    mx = judge.m17(judge.losses(bx, "G"))
    print(f"defect: B0X H5-7.SREZ {mx:.6f} (ref {spec.REF_DEV_BASE_X}); КЛ1 {judge.m17(judge.losses(bx, 'F')):.10f}")
    ok = int(w.mask.sum()) == spec.N_DEFECT and n["B0"] == [0] and n["H5-25"] == [0] and n["B0X"] == n["H5-25X"] == n["H5-26X"] == [spec.N_DEFECT] and abs(mx - spec.REF_DEV_BASE_X) <= spec.M17_TOL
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
        r = T19.run_stage(stage, True, tables.raw_row(stage, row, paths), P, A)
        print(f"t19 {stage} / {row}: {r}")
        res.append({"ступень": stage, "строка": row, **r})
    pd.DataFrame(res).to_csv(Path(spec.TABLES) / "T19.csv", index=False, float_format=FMT)
    return 0


def check_t19(paths) -> int:
    log: list = []
    P, A = judge.base_world(paths, log)
    ok, line = T19.check_known(fit.load_raw("B0", paths)[0], P, A, paths, log)
    print("t19:", line)
    try:
        T19.run_stage("H5-25", False, [], P, A)
        ok = False
    except SystemExit:
        pass
    print("t19: OK" if ok else "t19: РАСХОЖДЕНИЕ")
    return 0 if ok else 1


def run_sdvig(paths) -> int:
    """Д1: SDVIG.csv — первая строка журнала листа; код возврата 1, если есть признак, не прошедший проверку."""
    bad_sha = ext.sha_problems()
    w = fit.World(paths)
    R = {n: ext.read_series(n) for n in spec.SERIES}
    df = sdvig.table(w.P, w.pr, w.T)
    rz = sdvig.razbor(w.P, w.pr, w.T, R, df)
    Path(spec.TABLES).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(spec.TABLES) / "SDVIG.csv", index=False, float_format=FMT)
    rz.to_csv(Path(spec.TABLES) / "SDVIG_RAZBOR.csv", index=False, float_format=FMT)
    print(df.pivot_table(index="признак", columns=["форма", "цель"], values="argmax k", aggfunc="first").to_string())
    print(rz.to_string())
    print("sdvig: sha внешних файлов", "OK" if not bad_sha else bad_sha)
    out, used = sdvig.blocked(rz), {f for b in spec.BLOCKS.values() for f in b}
    print("sdvig: не в расчёт:", out or "нет", "; в блоках из них:", sorted(used & set(out)) or "нет", "; заявлено заблокированными:", list(spec.D1_BLOCKED))
    return 0 if not bad_sha and not (used & set(out)) and set(out) == set(spec.D1_BLOCKED) else 1


def run(mode: str, arg, paths) -> int:
    simple = {"--known": known, "--check-judge": judge_known, "--check-defect": defect, "--check-t19": check_t19, "--t19": t19_accepted, "--sdvig": run_sdvig}
    if mode in simple:
        return simple[mode](paths)
    if mode == "--sums":
        bad = ext.sha_problems()
        print("sums: OK" if not bad else f"sums: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    if mode == "--check-order":
        bad = order_problems()
        print("order: OK" if not bad else f"order: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    if mode == "--status":
        rows, total, stale = fit.status(paths)
        for r in rows:
            print(r)
        print(f"всего моделей бустинга {total} из {spec.N_MODELS}, устаревших {stale}")
        return 0 if total == spec.N_MODELS and stale == 0 and all(r["done"] == 9 for r in rows) else 1
    if mode == "--check-guard":
        w = fit.World(paths)
        bad = guard_problems(w.T)
        print(f"guard: max t⁺ в парах {w.pr['tp'].max().date()}, max дата {w.pr['date'].max().date()}, таблица признаков до {w.T.index.max().date()}")
        print("guard: OK" if not bad else f"guard: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    return tables.run(mode, paths)
