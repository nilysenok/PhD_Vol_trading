"""Лист H5, круг 2: таблицы раздела «Что меняется при замене I5 на XL6·К1» и входов вне git.

`t_inputs` — наборы входов по якорям и зёрнам (из служебных json рядов); `t_b2cmp` — В2 рядом для XL6·К1 и I5·К1 (тот же код `lest_xg5.decide`); `t_y2019` — 2019: четыре ряда и цель;
`t_outside` — файлы пакета вне git: ссылки, sha256, копии. Снимочные части (строки `S3_DM.csv`, число строк реестра по веткам, наличие файлов в других копиях, отслеживание git)
читаются живыми только при `--write` (`s3dm_facts`, `branch_facts`, `copies_live`), `--check` берёт их из `h5_snap.csv` / `h5_copies.csv` (класс № 178).
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path

from models_v2.gl3v.common import m17
from models_v2.gl3v.lest_xg5 import decide, spec as S
from models_v2.gl3v.t2 import core as T2C
from models_v2.gl3v.xgbfix import h5_pack as P, h5_snap as SN

S3DM = "docs/plany/xgb/spec/S3_DM.csv"
HARJ_ID = "T1c10.E1"  # точная HAR-J h5 (роль exact в выпуске R14), КЛ1
S3_SPECS = {"cur": "XL6K1", "cur_i5": "I5K1"}
S3_FIELDS = ("m17_x", "m17_base", "rel_pct", "p_one", "p_rev", "p_two", "n_rows")
FEATURES_PIT = "data/regen/features_pit_v3.parquet"
FEATURES_ALL = "moex_volatility/data/features/features_all.parquet"
REESTR_REL = "docs/otchety/gl3v/REESTR.csv"
NOT_RECORDED = "не записано"


# ---- (а) наборы входов -----------------------------------------------------------------------------------------------------------------------------------------------------
def fit_sets(meta: dict) -> list:
    """[(якорь, зерно, входы | None)] по записям `models` json ряда: `cols` — индексы в `features_all`; нет `cols` — единый перечень `features` json; нет и его — None («не записано»)."""
    allf, fixed = meta.get("features_all"), meta.get("features")
    out = []
    for m in meta["models"]:
        if "cols" in m and allf:
            feats = tuple(allf[i] for i in m["cols"])
        else:
            feats = tuple(fixed) if fixed else None
        out.append((int(m["anchor"]), int(m.get("seed", meta.get("seed", 0))), feats))
    return out


def merge_sets(metas: list) -> dict:
    """{(якорь, зерно): входы} по нескольким json (dev, add): повторное обучение того же (якорь, зерно) обязано дать тот же набор, иначе SystemExit."""
    got = {}
    for meta in metas:
        for a, s, f in fit_sets(meta):
            if (a, s) in got and got[(a, s)] != f:
                raise SystemExit(f"якорь {a}, зерно {s}: наборы входов повторного обучения различаются")
            got.setdefault((a, s), f)
    return got


def input_paths(sid: str) -> list:
    return [(S.series_path("XL6", st, s) if sid == "XL6K1" else S.U.series_path("XG5", "I5", st, s)).with_suffix(".json") for st in ("dev", "add") for s in S.SEEDS3]


def t_inputs() -> tuple:
    """Набор входов на каждое обучение (якорь × зерно) XL6·К1 и I5·К1; `set_no` — номер набора по порядку первого появления; нет перечня — «не записано» с путём json."""
    rows = []
    for sid in ("XL6K1", "I5K1"):
        paths = input_paths(sid)
        got = merge_sets([json.loads(p.read_text(encoding="utf-8")) for p in paths])
        order = []
        for k in sorted(got):
            if got[k] not in order:
                order.append(got[k])
        for (a, s), f in sorted(got.items()):
            src = "json: models[].cols → features_all" if sid == "I5K1" else "json: features (один перечень на все обучения)"
            rows.append({"series": sid, "anchor": a, "seed": s, "set_no": order.index(f) + 1 if f else "", "features": "+".join(f) if f else NOT_RECORDED, "source": src if f else f"{NOT_RECORDED}: {SN_rel(paths[0])}"})
    return ["series", "anchor", "seed", "set_no", "features", "source"], rows


def SN_rel(p: Path) -> str:
    return str(Path(os.path.abspath(p)).relative_to(S.ROOT))


# ---- (в) В2 рядом ------------------------------------------------------------------------------------------------------------------------------------------------------------
def b2_of(L, m17_full: float, gate: float | None = None) -> dict:
    """Величины и флаги В2 для таблицы потерь пары (a — кандидат, b — база K2): тот же код `decide`, что у XL6·К1."""
    m = decide.measures(L)
    row = {**m, "m17_full": m17_full}
    return {"m": m, "flags": decide.b2_flags(row, gate), "pass": decide.b2_pass(row, gate)}


def t_b2cmp(mk, own_full) -> tuple:
    """В2 для XL6·К1 и I5·К1 рядом: сводка, по годам dev, по бумагам dev. `mk(sid)` — таблица потерь dev (кандидат против K2), `own_full(sid)` — М17 full ряда."""
    rows = []
    for sid in ("XL6K1", "I5K1"):
        r = b2_of(mk(sid), own_full(sid))
        m = r["m"]
        items = [("loss_dev_pct", m["loss_pct"]), ("tickers_ok", m["tickers_ok"]), ("years_ok", m["years_ok"]), ("crisis_pct", m["crisis"]), ("max_ticker_pct", m["max_ticker"]), ("max_year_pct", m["max_year"]),
                 ("m17_full", own_full(sid)), ("b2_pass", int(r["pass"]))]
        rows += [{"kind": "item", "series": sid, "key": k, "value": v, "ok": ""} for k, v in items]
        rows += [{"kind": "year", "series": sid, "key": int(y), "value": float(v), "ok": int(v <= decide.THR["lim"])} for y, v in sorted(m["years"].items())]
        rows += [{"kind": "ticker", "series": sid, "key": t, "value": float(v), "ok": int(v <= decide.THR["lim"])} for t, v in sorted(m["tickers"].items())]
    return ["kind", "series", "key", "value", "ok"], rows


# ---- (г) 2019 ----------------------------------------------------------------------------------------------------------------------------------------------------------------
def s3dm_facts() -> list:
    """Строки листа С (`S3_DM.csv`): XL6·К1 и I5·К1 против точной HAR-J h5, окно 2019 — только поля `S3_FIELDS`; плюс sha256 файла."""
    p = S.ROOT / S3DM
    rows = [r for r in csv.DictReader(p.open(encoding="utf-8", newline="")) if r["h"] == "5" and r["window"] == "2019" and r["base_id"] == HARJ_ID and r["spec"] in S3_SPECS]
    out = [("file", S3DM, P.sha256_file(p))]
    for r in rows:
        out += [("s3dm", f"{S3_SPECS[r['spec']]}|{k}", r[k]) for k in S3_FIELDS]
    if len(rows) != 2:
        raise SystemExit(f"{S3DM}: ожидались две строки (XL6·К1, I5·К1) h5 2019 против {HARJ_ID}, найдено {len(rows)}")
    return out


def t_y2019(A_windows: list, F: dict, tg: float) -> tuple:
    """2019: М17 года четырёх рядов (XL6·К1, I5·К1, D1·К1 — из `h5_windows.csv`; точная HAR-J — из строки листа С, снимок), отклонение от цели и разница к точной HAR-J, %.
    Сверка: М17 XL6·К1 и I5·К1 в листе С равен пересчёту (иначе SystemExit — разные строки / ряды)."""
    g = lambda k: float(SN.fact(F, k, "s3dm"))  # noqa: E731
    base = g("XL6K1|m17_base")
    rows = []
    for sid in ("XL6K1", "I5K1", "D1K1"):
        w = next(r for r in A_windows if r["series"] == sid and r["window"] == "y2019")
        mine = float(w["m17"])
        if sid in S3_SPECS.values() and abs(g(f"{sid}|m17_x") - mine) > 1e-9:
            raise SystemExit(f"{sid}: М17 2019 листа С {g(f'{sid}|m17_x')} ≠ пересчёту {mine}")
        rows.append({"series": sid, "m17_year": mine, "pooled": float(w["d1"]), "vs_target_pct": 100.0 * (mine / tg - 1.0), "vs_harj_pct": 100.0 * (mine / base - 1.0),
                     "p_two_harj": g(f"{sid}|p_two") if sid in S3_SPECS.values() else "", "source": f"{S3DM} (строка h=5, 2019, база {HARJ_ID})" if sid in S3_SPECS.values() else f"расчёт: М17 года к М17 {HARJ_ID} из {S3DM}"})
    rows.append({"series": "HARJ_EXACT", "m17_year": base, "pooled": "", "vs_target_pct": 100.0 * (base / tg - 1.0), "vs_harj_pct": 0.0, "p_two_harj": "", "source": f"{S3DM}, base_id {HARJ_ID}, КЛ1"})
    return ["series", "m17_year", "pooled", "vs_target_pct", "vs_harj_pct", "p_two_harj", "source"], rows


# ---- (е) входы вне git -------------------------------------------------------------------------------------------------------------------------------------------------------
def outside_files() -> list:
    """[(группа, путь от корня)]: ряды XL6, I5, K2, D1, порядок строк, панели."""
    rel = lambda p: SN_rel(p)  # noqa: E731
    out = [("XL6", rel(S.series_path("XL6", st, s).with_suffix(x))) for st in ("dev", "add") for s in S.SEEDS3 for x in (".parquet", ".json")]
    out += [("I5", rel(S.U.series_path("XG5", "I5", st, s).with_suffix(x))) for st in ("dev", "add") for s in S.SEEDS3 for x in (".parquet", ".json")]
    out += [("K2", f"data/regen/gl3v/T2/T2S5.K2_h5_{st}_s{s}.parquet") for st in ("dev", "add") for s in S.SEEDS3] + [("D1", f"data/regen/gl3v/U/T2S2/D1_h5_s{s}.parquet") for s in S.SEEDS3]
    return out + [("порядок строк", rel(T2C.ORDER)), ("панель", FEATURES_PIT), ("панель", FEATURES_ALL)]


def sibling_copies() -> list:
    """Другие рабочие копии проекта рядом с этой (только чтение): [(короткое имя, корень)]."""
    me = S.ROOT.name
    return [(("основная" if d.name == "PhD_Vol_trading" else d.name[len("PhD_Vol_trading"):]), d) for d in sorted(S.ROOT.parent.glob("PhD_Vol_trading*")) if d.is_dir() and d.name != me]


def copies_live() -> list:
    """Строки `h5_copies.csv`: путь, отслеживается ли git (в этой копии), в каких копиях файл есть (sha256 совпал / иной); только чтение."""
    files = outside_files()
    tracked = set(subprocess.run(["git", "-C", str(S.ROOT), "ls-files", "--", *[f for _, f in files]], capture_output=True, text=True, check=True).stdout.splitlines())
    out = []
    for _, f in files:
        mine = P.sha256_file(S.ROOT / f) if (S.ROOT / f).exists() else ""
        same, other = [], []
        for name, d in sibling_copies():
            if (d / f).is_file() and mine:
                (same if P.sha256_file(d / f) == mine else other).append(name)
        out.append({"path": f, "in_git": "да" if f in tracked else "нет", "copies": f"совпал: {', '.join(same) or '—'}; иной: {', '.join(other) or '—'}"})
    return out


def branch_facts() -> list:
    """Число строк `LAD.XG5` в `REESTR.csv` каждой локальной ветки (только ненулевые): тройки (`reestr_branch`, ветка, число)."""
    br = subprocess.run(["git", "-C", str(S.ROOT), "for-each-ref", "--format=%(refname:short)", "refs/heads"], capture_output=True, text=True, check=True).stdout.split()
    out = []
    for i in range(0, len(br), 40):
        r = subprocess.run(["git", "-C", str(S.ROOT), "grep", "-c", "LAD.XG5", *br[i:i + 40], "--", REESTR_REL], capture_output=True, text=True)
        out += [("reestr_branch", ln.split(":")[0], ln.rsplit(":", 1)[1]) for ln in r.stdout.splitlines() if ln.rsplit(":", 1)[-1].isdigit()]
    return out


def t_outside(frozen: list) -> tuple:
    """Таблица `h5_outside.csv`: локальные поля (ссылка, куда ведёт, sha256, размер) — с диска копии; `in_git` и `copies` — из снимка `h5_copies.csv` (`frozen`)."""
    fz = {r["path"]: r for r in frozen}
    rows = []
    for grp, f in outside_files():
        p = S.ROOT / f
        ex = p.exists()
        rows.append({"group": grp, "path": f, "in_git": fz[f]["in_git"], "symlink": "да" if os.path.islink(p) else "нет", "link_target": os.readlink(p) if os.path.islink(p) else "",
                     "real_path": os.path.realpath(p) if ex else "", "sha256": P.sha256_file(p) if ex else "", "bytes": p.stat().st_size if ex else "", "copies": fz[f]["copies"]})
    return ["group", "path", "in_git", "symlink", "link_target", "real_path", "sha256", "bytes", "copies"], rows
