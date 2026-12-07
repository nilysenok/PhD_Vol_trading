"""Команды ворот `--full --vid X` и `--t19 --vid X`: одноразовые, с замком; отказ до чтения данных без строки «разрешено» в `docs/plany/lgbm/VOROTA.csv` (образец — `lgbm_h5a.gate`).

Идентификатор строки ворот: `H5-NH5.<вид>.full` / `H5-NH5.<вид>.t19`; sha256 в строке — `code_sha()` (файлы пакета + замыкание `lgbm_h5a` + `lgbm_nht.chain/guard`).
Порядок: предусловия (данные не читаются, ничего не пишется) → замок O_EXCL → чтение (предикат даты) → счёт → запись результата. Сбой после замка замок оставляет: повтор — только решением дирижёра.
full: годы 2017–2025, даты ≤ 2026-02-03; dev-часть ряда обязана равняться dev-ряду вида (1e-12). t19 (Т70, Т75): обучение по цели ≤ 31.12.2017, 2018 — валидация и слои, опора 2018–2019 — из `OPORA_T2019`.
В листе В26-H5 обе команды на настоящих данных НЕ запускались (проверены на синтетике).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5a import closure as h5closure
from models_v2.gl3v.lgbm_nh5 import fit, opora, run, spec
from models_v2.gl3v.lgbm_nhc import chtenie
from models_v2.gl3v.lgbm_nht import chain, guard

ALLOWED = "разрешено"
SEED_COLS = tuple(f"G_s{s}" for s in spec.SEEDS)
TRAIN_END, VAL_YEAR, TEST_YEAR = pd.Timestamp("2017-12-31"), 2018, 2019


class Refusal(Exception):
    """Отказ до чтения данных (предусловия) или в ходе расчёта (замок остаётся)."""


@dataclass(frozen=True)
class Paths:
    vorota_csv: Path = spec.VOROTA
    out: Path = spec.OUT

    def lock(self, vid: str, mode: str) -> Path:
        return self.out / f"GATE_STARTED.{vid}.{mode}.lock"

    def result(self, vid: str, mode: str) -> Path:
        return self.out / f"{mode.upper()}_{vid}.json"

    def series(self, vid: str, mode: str) -> Path:
        return self.out / f"{mode.upper()}_{vid}.parquet"

    def dev(self, vid: str) -> Path:
        return self.out / f"DEV_{vid}.parquet"


def candidate(vid: str, mode: str) -> str:
    return f"H5-NH5.{vid}.{mode}"


def code_sha() -> str:
    h = hashlib.sha256(h5closure.code_sha().encode())
    root = spec.REPO / "models_v2/gl3v"
    for p in sorted((root / "lgbm_nh5").glob("*.py")) + [root / "lgbm_nht/chain.py", root / "lgbm_nht/guard.py"]:
        h.update(str(p.relative_to(root)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def last_row(path: Path, cand: str) -> dict | None:
    """Последняя строка кандидата в VOROTA.csv (файл только дополняется) или None."""
    if not Path(path).exists():
        return None
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames is None or any(c not in rd.fieldnames for c in ("candidate", "status", "code_sha256")):
            return None
        rows = [r for r in rd if (r.get("candidate") or "").strip() == cand]
    return rows[-1] if rows else None


def preconditions(P: Paths, vid: str, mode: str, sha: str) -> list:
    """Причины отказа (пусто — можно открывать). Данные не читает, ничего не пишет."""
    bad, cand = [], candidate(vid, mode)
    row = last_row(P.vorota_csv, cand)
    if row is None:
        bad.append(f"нет строки {cand} в {Path(P.vorota_csv).name}")
    else:
        if (row.get("status") or "").strip() != ALLOWED:
            bad.append(f"статус строки {cand} не «{ALLOWED}»")
        if (row.get("code_sha256") or "").strip().lower() != sha:
            bad.append("sha256 кода в строке ворот не совпадает с текущим")
    for p in (P.result(vid, mode), P.series(vid, mode)):
        if p.exists():
            bad.append(f"ворота уже открывались: есть {p.name}")
    if P.lock(vid, mode).exists():
        bad.append(f"ворота уже начаты: есть замок {P.lock(vid, mode).name}")
    if mode == "full" and not P.dev(vid).exists():
        bad.append(f"нет dev-ряда {P.dev(vid).name} (сначала команда dev)")
    return bad


def start_lock(P: Paths, vid: str, mode: str, sha: str) -> None:
    P.out.mkdir(parents=True, exist_ok=True)
    fd = os.open(P.lock(vid, mode), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w") as fh:
        fh.write(f"ворота {candidate(vid, mode)} начаты {time.strftime('%Y-%m-%d %H:%M:%S')}; sha кода {sha}\n")


def write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def run_full(W: run.World, vid: str, P: Paths, sha: str) -> dict:
    """Годы 2017–2025: ряд, dev-часть = dev-ряд (1e-12), М17 full в чтениях А и Б, по годам; пишет ряд и результат."""
    t0 = time.time()
    S, meta, _ = run.run_view(W, vid, spec.FULL_YEARS, spec.LIMIT)
    D = pd.read_parquet(P.dev(vid))
    part = S[S["date"] <= D["date"].max()].reset_index(drop=True)
    same = len(part) == len(D) and all((part[c].to_numpy() == D[c].to_numpy()).all() for c in ("date", "ticker"))
    mx = max(float(np.max(np.abs(np.log(part[f"G_s{s}"].to_numpy(float)) - np.log(D[f"G_s{s}"].to_numpy(float))))) for s in spec.SEEDS) if same else float("nan")
    if not (same and mx <= spec.DEV_TOL):
        raise Refusal(f"dev-часть полного прогона не равна dev-ряду (ключи равны: {same}, max |Δ ln G| = {mx!r}); результат не записан; замок оставлен")
    if pd.to_datetime(S["date"]).max() > spec.LIMIT or pd.to_datetime(S["tp"]).max() > spec.LIMIT:
        raise Refusal("в ряду full есть дата позже 2026-02-03; результат не записан; замок оставлен")
    S.to_parquet(P.series(vid, "full"), index=False)
    res = {"candidate": candidate(vid, "full"), "m17_full_A": chtenie.m17(S, "A", "full", "tp", SEED_COLS)["m17"], "m17_full_B": chtenie.m17(S, "B", "full", "tp", SEED_COLS)["m17"],
           "rows": int(len(S)), "dev_part_max_dlnG": mx, "code_sha256": sha, "series_sha256": hashlib.sha256(P.series(vid, "full").read_bytes()).hexdigest(), "models": meta,
           "reads": W.log, "seconds": round(time.time() - t0, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(P.result(vid, "full"), res)
    return res


def _pred(pr: pd.DataFrame, D: fit.Design, m, idx: np.ndarray) -> pd.DataFrame:
    return pr.loc[idx, ["date", "ticker", "tp"]].assign(rv=pr.loc[idx, "y"].to_numpy(), f=fit.predict(m, D, idx)).reset_index(drop=True)


def run_t19(sp: dict, pr: pd.DataFrame, Xs: np.ndarray, y: np.ndarray, m_op: pd.DataFrame, anchors: pd.DataFrame, vid: str, P: Paths, sha: str) -> dict:
    """Тест 2019 (Т70, Т75): модель на парах с целью ≤ 31.12.2017; 2018 — пул КЛ1 и вес среза (слои `lgbm_nht.chain`), 2019 — оценка. Дообучения на 2018 нет."""
    t0, D = time.time(), fit.Design(Xs, y, m_op, vid)
    yr = pd.to_datetime(pr["date"]).dt.year.to_numpy()
    train = pr.index[pd.to_datetime(pr["tp"]) <= TRAIN_END].to_numpy()
    guard.check_train(pr, train)
    frames, cs = [], {}
    for s in spec.SEEDS:
        mod, n = fit.fit_on(pr, D, train, VAL_YEAR, sp, s)
        pool = chain.pool_of(_pred(pr, D, mod, pr.index[yr == VAL_YEAR].to_numpy()))
        test = _pred(pr, D, mod, pr.index[yr == TEST_YEAR].to_numpy())
        chain.check_no_future(pool, test)
        tf = chain.test_frame(pool, test, anchors)
        frames.append(tf)
        cs[s] = (float(tf["c"].iloc[0]), n)
    g = chain.m17(frames, "G")
    guard.log_opening(P.out / "OPENINGS_NH5.jsonl", f"{candidate(vid, 't19')}", g)
    res = {"candidate": candidate(vid, "t19"), "m17_t19_G": g, "m17_t19_F_kl1": chain.m17(frames, "F"), "m17_t19_raw": chain.m17(frames, "f"), "kl1_c_and_n_fit": cs,
           "rows": int(len(frames[0])), "code_sha256": sha, "seconds": round(time.time() - t0, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    pd.concat([f.assign(seed=s) for s, f in zip(spec.SEEDS, frames)], ignore_index=True).to_parquet(P.series(vid, "t19"), index=False)
    write_json(P.result(vid, "t19"), res)
    return res


def load_full(ext: Path, log: list) -> run.World:
    return run.load(ext, spec.OPORA, scope="full")


def load_t19(ext: Path, log: list) -> tuple:
    """(sp, pr, Xs, y, опора строк пар, якоря m252): пары ≤ 2019-12-30 (`lgbm_nht.h5run.prepare`), опора — файл прогона теста 2019."""
    from models_v2.gl3v.lgbm_nht import h5run
    from models_v2.gl3v.lgbm_t19 import cut
    sp, pr, Xs, y, A = h5run.prepare(ext, log)
    m = opora.attach(pr, opora.read(spec.OPORA_T19, cut.LAST, log, tp_bound=cut.TARGET_LAST))
    return sp, pr, Xs, y, m, A


def parse(a: list) -> tuple:
    mode, vid, root, i = None, None, None, 0
    while i < len(a):
        if a[i] in ("--full", "--t19"):
            mode = a[i][2:]
        elif a[i] in ("--vid", "--data-root") and i + 1 < len(a):
            vid, root = (a[i + 1], root) if a[i] == "--vid" else (vid, a[i + 1])
            i += 1
        else:
            return None, None, None, f"отказ: неизвестный аргумент {a[i]!r}"
        i += 1
    if mode is None or vid not in spec.VIEWS or not root:
        return None, None, None, "использование: --full|--t19 --vid P|O|PO --data-root P"
    return mode, vid, Path(root), None


def cli(a: list, P: Paths | None = None, loaders: dict | None = None) -> int:
    mode, vid, ext, err = parse(a)
    if mode is None:
        print(err)
        return 2
    P, sha = P or Paths(), code_sha()
    if (bad := preconditions(P, vid, mode, sha)):
        print(f"отказ --{mode} (данные не читались, ничего не записано):", *bad, sep="\n  - ")
        return 3
    start_lock(P, vid, mode, sha)
    log: list = []
    ld = loaders or {"full": load_full, "t19": load_t19}
    if mode == "full":
        res = run_full(ld["full"](ext, log), vid, P, sha)
        print(f"{res['candidate']}: М17 full А {res['m17_full_A']:.6f}, Б {res['m17_full_B']:.6f}; dev-часть = dev-ряду (max |Δ ln G| {res['dev_part_max_dlnG']!r})")
    else:
        res = run_t19(*ld["t19"](ext, log), vid, P, sha)
        print(f"{res['candidate']}: М17 теста 2019 {res['m17_t19_G']:.6f}")
    return 0
