"""`--gate` и `--check`. Ворота открываются один раз; всё, что может отказать без чтения данных, проверяется ДО замка.

Порядок `gate`: (0) кандидат с барами — отказ; (1) строка `VOROTA.csv` (последняя, «разрешено», sha кода = текущему), результат/замок ещё не записаны,
отметка `--dev-equal` с тем же sha; (2) замок-файл `<кандидат>.GATE_LOCK` создаётся эксклюзивно; (3) чтение данных (предикат даты — в `env`);
(4) сверка базы F2f full (0,373668 ± 5e-7) ДО расчёта кандидата; (5) расчёт; (6) сверка dev-части побитно с проверенными рядами и М17 dev;
(7) запись рядов full, результата `.csv` и `.md`. Любой сбой после замка пишет `GATE_ABORT.txt` (причина, без чисел) и оставляет замок.
Исключение: сбой сверки базы (4) снимает замок — ни одно число кандидата не посчитано.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h1a import metrics
from models_v2.gl3v.lgbm_h1f import closure, devcmp, pipe, score, spec, vorota
from models_v2.gl3v.lgbm_h1f.vorota import Refusal


def _frames(mine: dict, pr: pd.DataFrame) -> tuple:
    tp = pr[["date", "ticker", "tp"]]
    seeds = {s: f.merge(tp, on=["date", "ticker"], how="left", validate="one_to_one") for s, f in mine["ens"].items()}
    return seeds, metrics.geo(mine["ens"]).merge(tp, on=["date", "ticker"], how="left", validate="one_to_one")


def _write_series(c: spec.Cand, p: dict, mine: dict, pr: pd.DataFrame, meta: dict) -> tuple:
    seeds, geo = _frames(mine, pr)
    for s, f in seeds.items():
        f.to_parquet(p["seed"](s))
    geo.to_parquet(p["series"])
    longs = [mine[k][s].assign(part=k, seed=s) for k in devcmp.PARTS for s in sorted(mine[k])]
    pd.concat(longs, ignore_index=True).to_parquet(p["parts"])
    Path(p["meta"]).write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return geo, score.series_sha(p["series"])


def gate(name: str, env, vorota_path: Path | None = None, out: Path | None = None, docs: Path | None = None, threads: int = 3,
         sha: str | None = None) -> dict:
    c = spec.cand(name)
    if c.bars:
        raise Refusal(f"{name}: бары M10 в режиме full не готовятся в этом листе (ждёт решения владельца, вопрос Т4)")
    sha, out, docs = sha or closure.code_sha(), Path(out or spec.OUT), Path(docs or spec.DOCS)
    p = spec.paths(c, out, docs)
    vorota.check_all(name, sha, p, Path(vorota_path or spec.VOROTA))
    out.mkdir(parents=True, exist_ok=True)
    try:
        lock = open(p["lock"], "x", encoding="utf-8")
    except FileExistsError:
        raise Refusal("замок ворот уже существует")
    with lock:
        lock.write(f"ворота начаты {time.strftime('%Y-%m-%d %H:%M:%S')}; код {sha}\n")
    t0 = time.time()
    try:
        return _open(c, env, p, sha, threads, t0)
    except Refusal:
        raise
    except Exception as e:
        Path(p["abort"]).write_text(f"{type(e).__name__}: {e}\nзамок оставлен; ворота не открыты повторно\n", encoding="utf-8")
        raise


def _open(c: spec.Cand, env, p: dict, sha: str, threads: int, t0: float) -> dict:
    inp, F = env.inputs(c)
    base = env.base()
    try:
        score.check_base(base)
    except ValueError as e:
        Path(p["lock"]).unlink()  # число кандидата не считалось — ворота не открыты, замок снят
        raise Refusal(f"сверка базы не сошлась, кандидат не считался: {e}")
    mine = pipe.run(c, inp, F, env.spec(), env.years, threads)
    pr = inp[0]
    dd = devcmp.diff(mine, env.saved(c), devcmp.dev_keys(pr))
    if not dd["ok"] or dd["max_dln_f"] != 0.0:
        raise RuntimeError(f"dev-часть расходится с проверенными рядами: keys_equal={dd['keys_equal']}, bitwise={dd['bitwise']}")
    meta = {"candidate": c.name, "code_sha256": sha, "steps": mine["meta"], "reads": getattr(env, "reads", []), "dev_diff_parts": dd["parts"]}
    geo, ssha = _write_series(c, p, mine, pr, meta)
    res = score.evaluate(c, geo, base, ssha, sha, time.time() - t0)
    if abs(res["m17_dev"] - c.m17_dev) > spec.TOL_DEV:
        raise RuntimeError("М17 dev ряда не совпал с записанным при отборе")
    Path(p["res_csv"]).parent.mkdir(parents=True, exist_ok=True)
    Path(p["res_csv"]).write_text(score.to_csv(res), encoding="utf-8")
    Path(p["res_md"]).write_text(score.to_md(res), encoding="utf-8")
    return res


def check(name: str, env, out: Path | None = None, docs: Path | None = None, sha: str | None = None) -> list:
    """Пересчёт результата из записанного ряда и сверка с записанным; ничего не пишет. Возвращает список замечаний."""
    c = spec.cand(name)
    p = spec.paths(c, Path(out or spec.OUT), Path(docs or spec.DOCS))
    miss = [str(p[k]) for k in ("series", "res_csv", "res_md") if not Path(p[k]).is_file()]
    if miss:
        return [f"нет файлов: {miss}"]
    csv_text = Path(p["res_csv"]).read_text(encoding="utf-8")
    rec = score.from_csv(csv_text)
    frame = pd.read_parquet(p["series"])
    new = score.evaluate(c, frame, env.base(), score.series_sha(p["series"]), rec["code_sha256"], rec["wall_s"])
    bad = [f"{k}: записано {rec[k]!r}, пересчёт {new[k]!r}" for k in score.COLS if rec[k] != new[k]]
    if score.to_md(rec) != Path(p["res_md"]).read_text(encoding="utf-8"):
        bad.append("VOROTA_REZULTAT.md не равен отрисовке из .csv")
    cur = sha or closure.code_sha()
    if rec["code_sha256"] != cur:
        bad.append(f"код изменён после ворот: записан {rec['code_sha256']}, сейчас {cur}")
    return bad
