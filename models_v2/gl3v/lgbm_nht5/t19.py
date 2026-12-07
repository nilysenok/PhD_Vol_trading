"""`--t19 --cand X`: одноразовый тест 2019 одного кандидата-смеси (замок; отказ до чтения данных без строки «разрешено» в VOROTA.csv для `H5-T2.<X>.t19` и совпадения sha кода).

Порядок: предусловия (данные не читаются, ничего не пишется) → замок O_EXCL → чтение (`lgbm_nht.h5run.prepare`, предел 2019-12-30; опора: до 2018 года — общий файл, с 2018 года — файл прогона) →
члены кандидата (обучение ≤ 31.12.2017; слои КЛ1 и срез: 2018 — PIT, 2019 — заморожены на 31.12.2018) → смесь и слой `S` на строках 2018 и 2019 годов (вес 2018 — по закрытым парам, цель ≤ d; вес 2019 — заморожен на 31.12.2018, Т82) → М17 строк 2019 года.
Сбой после замка пишет `ABORT` и замок оставляет. `--dry`: тот же путь до границы оценки (2019 год из памяти убирается до обучения; потерь 2019 года нет), без замка и без VOROTA.
В листе В29-T19E на настоящих данных без `--dry` НЕ запускалась.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nh5 import opora, vorota
from models_v2.gl3v.lgbm_nht import guard as gt, h5run
from models_v2.gl3v.lgbm_nht5 import members, mix, spec
from models_v2.gl3v.lgbm_nhv import guard as gv, spec as Sv
from models_v2.gl3v.lgbm_t19 import cut

COLS = ["date", "ticker", "rv", "tp", "G"]
VAL_FIRST = pd.Timestamp("2018-01-01")


class Refusal(Exception):
    """Отказ до чтения данных (предусловия), в ходе расчёта (замок остаётся) или при несовпадении известного ответа."""


@dataclass(frozen=True)
class Paths:
    vorota_csv: Path = spec.VOROTA
    out: Path = spec.OUT

    def lock(self, n: str) -> Path:
        return self.out / f"GATE_STARTED.{spec.gate_id(n)}.lock"

    def abort(self, n: str) -> Path:
        return self.out / f"{spec.gate_id(n)}.GATE_ABORT.txt"

    def result(self, n: str) -> Path:
        return self.out / f"T19E_{n}.json"

    def series(self, n: str) -> Path:
        return self.out / f"T19E_{n}.parquet"

    def dry(self, n: str) -> Path:
        return self.out / f"DRY_{n}.json"


def code_sha() -> str:
    h = hashlib.sha256(vorota.code_sha().encode())
    root = spec.REPO / "models_v2/gl3v"
    extra = [root / "lgbm_nhv/guard.py", root / "lgbm_nhv/h5v.py", root / "lgbm_nhv/spec.py", root / "lgbm_nhs/layer.py", root / "lgbm_h22a/layers.py", root / "lgbm_t19/calib.py"]
    for p in sorted((root / "lgbm_nht5").glob("*.py")) + extra:
        h.update(str(p.relative_to(root)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def preconditions(P: Paths, name: str, sha: str) -> list:
    """Причины отказа (пусто — можно открывать). Данные не читает, ничего не пишет."""
    bad = []
    if name not in {c.name for c in spec.candidates()}:
        return [f"кандидата {name!r} нет в списке из 28"]
    if name == spec.OPENED:
        bad.append(f"кандидат {name} уже открыт в круге 3 (тест 2019 — не повторять)")
    row = vorota.last_row(P.vorota_csv, spec.gate_id(name))
    if row is None:
        bad.append(f"нет строки {spec.gate_id(name)} в {Path(P.vorota_csv).name}")
    else:
        if (row.get("status") or "").strip() != vorota.ALLOWED:
            bad.append(f"статус строки {spec.gate_id(name)} не «{vorota.ALLOWED}»")
        if (row.get("code_sha256") or "").strip().lower() != sha:
            bad.append("sha256 кода в строке ворот не совпадает с текущим")
    bad += [f"ворота уже открывались: есть {p.name}" for p in (P.result(name), P.series(name), P.abort(name)) if p.exists()]
    if P.lock(name).exists():
        bad.append(f"ворота уже начаты: есть замок {P.lock(name).name}")
    return bad


def start_lock(P: Paths, name: str, sha: str) -> None:
    P.out.mkdir(parents=True, exist_ok=True)
    fd = os.open(P.lock(name), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w") as fh:
        fh.write(f"ворота {spec.gate_id(name)} начаты {time.strftime('%Y-%m-%d %H:%M:%S')}; sha кода {sha}\n")


def read_opora(general: Path, run: Path, log: list) -> pd.DataFrame:
    """Строки с датой до 2018 года — общий файл (честные якоря), с 2018 года — файл прогона; предикат даты ≤ 2019-12-30 и цели ≤ 2020-02-10 при чтении."""
    def rd(p: Path, lo, hi):
        d = pd.read_parquet(p, columns=opora.COLS, filters=[("date", ">=", lo), ("date", "<", hi), ("tp", "<=", cut.TARGET_LAST)])
        d["date"] = pd.to_datetime(d["date"])
        log.append({"file": str(p), "date_from": str(lo.date()), "date_until": str(hi.date()), "rows": int(len(d))})
        return d
    g, t = rd(Path(general), pd.Timestamp("1990-01-01"), VAL_FIRST), rd(Path(run), VAL_FIRST, cut.LIMIT)
    gv.check_opora_split(g, t)
    out = pd.concat([g, t], ignore_index=True)
    if out.duplicated(["ticker", "date"]).any() or (len(out) and out["date"].max() > cut.LAST):
        raise Refusal("опора: дубли ключей или дата позже 2019-12-30")
    return out


def load_env(ext: Path, log: list) -> tuple:
    """(sp, пары pr, F15, ln y, опора m, якоря): настоящие читатели прогона теста 2019 (`h5run.prepare`) и опора с разделом общий файл / файл прогона."""
    sp, pr, Xs, y, A = h5run.prepare(ext, log)
    m = opora.attach(pr, read_opora(Sv.opora_general(5), Sv.opora_run(5), log))
    return sp, pr, Xs, y, m, A


def trim_to_2018(W: tuple) -> tuple:
    """Сухой прогон: строки 2019 года убираются из памяти до обучения (потерь 2019 года нет). (W без 2019, число убранных строк, из них без опоры — членам O, PO и слою S опора нужна на каждой)."""
    sp, pr, Xs, y, m, A = W
    keep = (pd.to_datetime(pr["date"]).dt.year <= 2018).to_numpy()
    no_opora = int((~opora.has_opora(m[~keep])).sum())
    return (sp, pr[keep].reset_index(drop=True), Xs[keep], y[keep], m[keep].reset_index(drop=True), A), int((~keep).sum()), no_opora


def full_frames(per: dict) -> dict:
    """Члены: кадры зёрен со строками 2018 (PIT) и 2019 (заморожено на 31.12.2018) годов подряд."""
    return {m: [pd.concat([v[COLS], t[COLS]], ignore_index=True) for v, t in zip(d["val"], d["test"])] for m, d in per.items()}


def evaluate_test(c: spec.Cand, per: dict, hj: pd.DataFrame) -> dict:
    """Смесь и слой `S` на строках 2018+2019; вес 2018 — PIT (закрытые пары, цель ≤ d), вес 2019 — один, на 31.12.2018 (Т82: даты обрезаны сверху D_STAR). М17 валидации (2018) и теста (2019). Здесь и только здесь считаются потери 2019 года."""
    fr = mix.candidate_frames(c, full_frames(per), hj, frozen=True)
    yr = [pd.to_datetime(f["date"]).dt.year.to_numpy() for f in fr]
    val, test = [f[y == 2018] for f, y in zip(fr, yr)], [f[y == 2019] for f, y in zip(fr, yr)]
    return {"frames": fr, "m17_val18": mix.m17(val), "m17_t19": mix.m17(test), "rows_test": int(len(test[0])), "w_mean_2019": float(np.mean([f["w"].mean() for f in test]))}


def table_value(name: str) -> float | None:
    p = spec.OUT / "VAL18_SMESI.json"
    return json.loads(p.read_text())["cands"][name]["m17"] if p.exists() else None


def open_test(c: spec.Cand, W: tuple, P: Paths, sha: str, log: list) -> dict:
    t0 = time.time()
    per = {m: members.member(W, m, test=True) for m in c.members}
    ev = evaluate_test(c, per, mix.hj_of(W[4]))
    ref = table_value(c.name)
    if ref is not None and abs(ev["m17_val18"] - ref) > spec.KNOWN_TOL:
        raise Refusal(f"М17 валидации в прогоне {ev['m17_val18']!r} ≠ таблица {ref!r}; результат не записан; замок оставлен")
    gt.log_opening(P.out / "OPENINGS_T19E.jsonl", spec.gate_id(c.name), ev["m17_t19"])
    pd.concat([f.assign(seed=s) for s, f in zip(spec.SEEDS, ev["frames"])], ignore_index=True).to_parquet(P.series(c.name), index=False)
    res = {"candidate": spec.gate_id(c.name), "m17_t19": ev["m17_t19"], "goal": spec.GOAL_H5, "passed": "да" if ev["m17_t19"] <= spec.GOAL_H5 else "нет", "m17_val18": ev["m17_val18"], "rows_test": ev["rows_test"],
           "w_mean_2019": ev["w_mean_2019"], "c_kl1": {m: [float(t["c"].iloc[0]) for t in d["test"]] for m, d in per.items()}, "n_train": {m: d["n_train"] for m, d in per.items()},
           "reads_problems": cut.reads_problems(log), "code_sha256": sha, "series_sha256": hashlib.sha256(P.series(c.name).read_bytes()).hexdigest(), "seconds": round(time.time() - t0, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    vorota.write_json(P.result(c.name), res)
    return res


def dry_run(c: spec.Cand, W: tuple, P: Paths, sha: str, log: list, dropped: int, no_opora: int) -> dict:
    """До границы оценки: члены на 2018 годе, смесь и слой `S` кандидата и его близнеца (с `S` / без) на строках 2018 года; потерь 2019 года нет."""
    t0 = time.time()
    per = {m: members.member(W, m, test=False) for m in c.members}
    hj, out = mix.hj_of(W[4]), {}
    for x in (c, spec.Cand(c.members, not c.s)):
        fr = mix.candidate_frames(x, {m: d["val"] for m, d in per.items()}, hj)
        ref = table_value(x.name)
        out[x.name] = {"m17_val18": mix.m17(fr), "rows": int(len(fr[0])), "w_mean": float(np.mean([f["w"].mean() for f in fr])), "diff_to_table": None if ref is None else abs(mix.m17(fr) - ref)}
    res = {"candidate": spec.gate_id(c.name), "mode": "dry", "rows_2019_removed_from_memory": dropped, "rows_2019_without_opora": no_opora, "val": out, "n_train": {m: d["n_train"] for m, d in per.items()},
           "reads_problems": cut.reads_problems(log), "code_sha256": sha, "loss_2019_computed": False, "seconds": round(time.time() - t0, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    P.out.mkdir(parents=True, exist_ok=True)
    vorota.write_json(P.dry(c.name), res)
    return res


def run(name: str, ext: Path, dry: bool = False, P: Paths | None = None, loader=None, sha: str | None = None) -> dict:
    """Точка входа команды. Отказ (`Refusal`) до чтения данных — предусловия; сбой после замка — `ABORT`, замок остаётся."""
    P, sha = P or Paths(), sha or code_sha()
    if dry:
        if name not in {c.name for c in spec.candidates()}:
            raise Refusal(f"кандидата {name!r} нет в списке из 28")
    elif (bad := preconditions(P, name, sha)):
        raise Refusal("; ".join(bad))
    c, log = spec.by_name(name), []
    if not dry:
        start_lock(P, name, sha)
    try:
        W = (loader or load_env)(ext, log)
        if dry:
            W, dropped, no_opora = trim_to_2018(W)
            return dry_run(c, W, P, sha, log, dropped, no_opora)
        return open_test(c, W, P, sha, log)
    except Refusal:
        raise
    except Exception as e:
        if not dry:
            P.abort(name).write_text(f"{type(e).__name__}: {e}\nзамок оставлен; ворота не открыты повторно\n", encoding="utf-8")
        raise
