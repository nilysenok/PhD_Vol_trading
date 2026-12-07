"""Одноразовые команды `--full --vid X` (шаги 2017–2025, ворота цели) и `--t19 --vid X` (прогон теста 2019 по Т70/Т75). Образец — `lgbm_h22m.gate`, `lgbm_h22f.vorota`.

Порядок: предусловия (до чтения данных и до записи: строка `H22-NH.<вид>.full|t19` со статусом «разрешено» и sha замыкания кода в `docs/plany/lgbm/VOROTA.csv`, нет замка и результата,
готовы dev-ряды вида) → замок (создаётся атомарно) → расчёт (`runners`) → запись ряда, `VOROTA_<id>.csv` и `.md`. Сбой после замка замок оставляет: повтор — только по решению дирижёра.
Лист В26-H22 эти команды на настоящих данных не запускал; проверены на синтетике (`tests/test_gl3v_lgbm_nh22.py`).
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_nh22 import spec as S

ALLOWED = "разрешено"
HERE = Path(__file__).resolve().parent
KINDS = {"--full": "full", "--t19": "t19"}
GOAL_FULL, GOAL_T19 = 0.850, 0.445


@dataclass(frozen=True)
class Paths:
    vorota_csv: Path = S.VOROTA_CSV
    data_dir: Path = S.DATA
    doc_dir: Path = S.DOC

    def lock(self, cid: str) -> Path:
        return self.data_dir / f"GATE_STARTED.{cid}.lock"

    def results(self, cid: str) -> tuple:
        return self.doc_dir / f"VOROTA_{cid}.csv", self.doc_dir / f"VOROTA_{cid}.md", self.data_dir / f"{cid}.series.parquet"


def cand_id(vid: str, kind: str) -> str:
    return f"H22-NH.{vid}.{kind}"


def closure_sha() -> str:
    """sha256 кода листа: все файлы пакета и замыкание обучения (`store.code_sha`)."""
    from models_v2.gl3v.lgbm_nh22 import store
    h = hashlib.sha256(store.code_sha().encode())
    for p in sorted(HERE.glob("*.py")):
        h.update(p.name.encode() + hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def last_row(path: Path, cid: str) -> dict | None:
    """Последняя строка кандидата в VOROTA.csv (файл только дополняется) или None."""
    if not Path(path).exists():
        return None
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames is None or any(c not in rd.fieldnames for c in ("candidate", "status", "code_sha256")):
            return None
        rows = [r for r in rd if (r.get("candidate") or "").strip() == cid]
    return rows[-1] if rows else None


def preconditions(vid: str, kind: str, paths: Paths, sha: str, dev_ok) -> list:
    """Причины отказа (пусто — можно открывать). Данные не читаются, ничего не пишется."""
    cid, bad, row = cand_id(vid, kind), [], last_row(paths.vorota_csv, cand_id(vid, kind))
    if row is None:
        bad.append(f"нет строки {cid} в {paths.vorota_csv.name}")
    else:
        if (row.get("status") or "").strip() != ALLOWED:
            bad.append(f"статус строки {cid} не «{ALLOWED}»")
        if (row.get("code_sha256") or "").strip().lower() != sha:
            bad.append("sha256 замыкания кода в строке ворот не совпадает с текущим")
    bad += [f"уже открывалось: есть {p.name}" for p in (*paths.results(cid), paths.lock(cid)) if p.exists()]
    if not bad and not dev_ok(vid):
        bad.append("нет готовых dev-рядов вида (b = 0, все шаги 2017–2021, все зёрна)")
    return bad


def write_result(paths: Paths, cid: str, res: dict, sha: str) -> None:
    csv_p, md_p, ser_p = paths.results(cid)
    for p in (csv_p, md_p, ser_p):
        p.parent.mkdir(parents=True, exist_ok=True)
    res["series"].to_parquet(ser_p, index=False)
    t = pd.DataFrame(res["rows"]).assign(code_sha256=sha, time=time.strftime("%d.%m.%Y %H:%M:%S"))
    t.to_csv(csv_p, index=False)
    md_p.write_text(f"# {cid}\n\n" + "\n".join(f"- {r['what']}: {r['m17']:.6f}" + (f" (цель {r['goal']:.3f})" if r.get("goal") else "") for r in res["rows"]) + "\n", encoding="utf-8")


def default_dev_ok(vid: str) -> bool:
    from models_v2.gl3v.lgbm_nh22 import store
    return store.status(S.EXT, (vid,), (0,))[vid][0] == len(store.jobs([vid], (0,)))


def main(mode: str, vid: str | None, root, paths: Paths | None = None, runner=None, dev_ok=default_dev_ok) -> int:
    kind = KINDS.get(mode)
    if kind is None or vid not in S.VIDS:
        print(f"отказ: режим {mode!r} или вид {vid!r} (допустимы {S.VIDS})")
        return 2
    paths, sha = paths or Paths(), closure_sha()
    cid = cand_id(vid, kind)
    if (bad := preconditions(vid, kind, paths, sha, dev_ok)):
        print(f"отказ {mode} (данные не читались, ничего не записано):", *bad, sep="\n  - ")
        return 3
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    with open(paths.lock(cid), "x") as fh:  # атомарно: второй процесс получит FileExistsError
        fh.write(json.dumps({"cid": cid, "sha": sha, "time": time.strftime("%d.%m.%Y %H:%M:%S")}) + "\n")
    if runner is None:
        from models_v2.gl3v.lgbm_nh22 import runners
        runner = runners.RUN[kind]
    res = runner(vid, root)
    write_result(paths, cid, res, sha)
    print(*(f"{r['what']}: {r['m17']:.6f}" for r in res["rows"]), sep="\n")
    return 0
