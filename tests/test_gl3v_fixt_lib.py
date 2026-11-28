"""Р5-FIXT: общие функции проверок манифестов FIX (не тесты). Ожидания читаются из текущего манифеста и архива `FIX/arhiv/`, а не зашиты под выпуск (класс № 224 (г)).
Числа сверяются независимым пересчётом М17 из рядов (свой код: QLIKE r − ln r − 1, среднее по зёрнам в потере, по бумагам, затем по 17 бумагам), без модулей, которые проверяются."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "docs/otchety/gl3v/FIX"
ARH = FIX / "arhiv"
HS = (1, 5, 22)
ORDER = ("exact", "simplest", "recommended")
CONTROL = "extra:контроль HAR-RV"  # метка строки контроля (толкование (101)): не версия HAR-J, ролей не несёт
EXC_92 = "(92) п. 3"  # единственное объявленное исключение из «точная = наиболее точная по dev»: прежняя точная
REF_DECISION = re.compile(r"\(\d{2,3}\)|\.csv|\.md|\.json")  # ссылка на номер решения или на файл-источник
TOL = 1.5e-4  # числа FIX_READY округлены до 4 знаков
COLS = ["date", "ticker", "rv", "f"]


def load(h: int) -> dict:
    return json.loads((FIX / f"FIX_h{h}.json").read_text(encoding="utf-8"))


def prev(h: int) -> dict:
    """Манифест прежнего выпуска: архив с именем коммита действующего манифеста."""
    return json.loads((ARH / f"FIX_h{h}_{load(h)['commit'][:8]}.json").read_text(encoding="utf-8"))


def is_control(v: dict) -> bool:
    return v["role"].startswith(CONTROL)


def key(v: dict) -> tuple:
    return (v["team"], v["series_id"], v["kl"])


def roles_table(vs: list) -> dict:
    """{модель: {роль: (id, КЛ)}} по полю r4.roles; противоречие (одна роль у двух версий) — исключение."""
    out: dict = {}
    for v in vs:
        for r in v["r4"]["roles"]:
            assert out.setdefault(v["model"], {}).setdefault(r, (v["series_id"], v["kl"])) == (v["series_id"], v["kl"]), (v["model"], r)
    return out


def derived_roles(v: dict) -> list:
    """Роли версии по её собственным полям: `role == exact` — точная; `recommended` — простейшая и рекомендованная."""
    return (["exact"] if v["role"] == "exact" else []) + (["simplest", "recommended"] if v["recommended"] else [])


def role_problems(vs: list, prev_vs: list | None = None) -> list:
    """Нарушения ролей: контроль HAR-RV с ролью; r4.roles ≠ выведенным из role/recommended; роль не у одной версии модели; точная не наиболее точная по dev
    без объявленного исключения (92) п. 3 (тогда она обязана быть точной и в прежнем выпуске)."""
    bad = [f"контроль {v['series_id']} {v['kl']} несёт роли {v['r4']['roles']}" for v in vs if is_control(v) and (v["r4"]["roles"] or v["recommended"])]
    for v in vs:
        want = [] if is_control(v) else derived_roles(v)
        if v["r4"]["roles"] != want:
            bad.append(f"{v['series_id']} {v['kl']}: r4.roles {v['r4']['roles']} ≠ выведено {want}")
    for m in {v["model"] for v in vs}:
        mine = [v for v in vs if v["model"] == m and not is_control(v)]
        for r in ORDER:
            n = sum(r in v["r4"]["roles"] for v in mine)
            bad += [] if n == 1 else [f"{m}: роль {r} у {n} версий"]
        ex = [v for v in mine if "exact" in v["r4"]["roles"]]
        nums = [x["numbers"].get("m17_dev") for x in mine if x["numbers"].get("m17_dev") is not None]
        if ex and ex[0]["numbers"].get("m17_dev") is not None and ex[0]["numbers"]["m17_dev"] > min(nums) + 1e-12:
            old_ex = [x["series_id"] for x in (prev_vs or []) if x["model"] == m and "exact" in x["r4"]["roles"]]
            if EXC_92 not in ex[0]["r4"]["decision"] or ex[0]["series_id"] not in old_ex:
                bad.append(f"{m}: точная {ex[0]['series_id']} не наиболее точная по dev и не объявлена прежней точной (92) п. 3")
    return bad


def decision_problems(vs: list, prev_vs: list) -> list:
    """У каждой версии есть ссылка на решение или файл-источник; «воспроизведено» — только при ссылке на проверку, в которой это слово есть;
    версия, которой нет в прежнем выпуске, не выдаётся за воспроизведённую."""
    old = {key(v) for v in prev_vs}
    bad = []
    for v in vs:
        t, st = f"{v['series_id']} {v['kl']}", v["verify"]["required"]
        d = v["r4"]["decision"]
        bad += [] if d and REF_DECISION.search(d) else [f"{t}: нет ссылки на решение или источник"]
        if st["status"] == "воспроизведено" and not any("воспроизведено" in r for r in st["refs"]):
            bad.append(f"{t}: «воспроизведено» без ссылки на проверку")
        if key(v) not in old and st["status"] == "воспроизведено":
            bad.append(f"{t}: новая версия выпуска выдана за воспроизведённую")
    return bad


def reissue_problems(old_vs: list, new_vs: list, strict: bool = True) -> list:
    """Прежний выпуск сохранён побитно: строка не исчезла, sha рядов и числа те же. strict=False: в новом выпуске допускаются добавленные файлы ряда (без смены прежних)."""
    new, bad = {key(v): v for v in new_vs}, []
    for o in old_vs:
        n = new.get(key(o))
        if n is None:
            bad.append(f"{key(o)}: строка исчезла")
            continue
        same = n["series"] == o["series"] if strict else all(n["series"].get(f) == s for f, s in o["series"].items())
        if not same:
            bad.append(f"{key(o)}: sha рядов изменены")
        if n["numbers"] != o["numbers"]:
            bad.append(f"{key(o)}: числа изменены")
    return bad


def moved_out_problems(prev_vs: list, vs: list) -> list:
    """Версия, потерявшая роль относительно прежнего выпуска, остаётся строкой с меткой extra: и без `recommended`."""
    now = {key(v): v for v in vs}
    bad = []
    for o in prev_vs:
        n = now[key(o)]
        if o["r4"]["roles"] and not n["r4"]["roles"] and not (n["role"].startswith("extra:") and not n["recommended"]):
            bad.append(f"{o['series_id']}: роль снята, строка не помечена extra")
    return bad


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def indep_m17(files: list, root: Path = ROOT) -> float | None:
    """М17 окна full (2017–2025) из файлов ряда: потеря строки — среднее QLIKE по зёрнам (inner по ключам), по бумагам, затем по 17.
    None — ряд не годится для независимого пересчёта (нет столбцов date, ticker, rv, f или файлы не покрывают 2017: окно full собирается из нескольких файлов)."""
    ls = []
    for f in files:
        if not set(COLS) <= set(pq.read_schema(root / f).names):
            return None
        d = pd.read_parquet(root / f, columns=COLS)
        d = d[d["rv"] > 0].copy()
        d["date"] = pd.to_datetime(d["date"])
        if d["date"].dt.year.min() > 2017:
            return None
        r = d.set_index(["date", "ticker"]).sort_index()
        q = r["rv"] / r["f"]
        ls.append((q - np.log(q) - 1.0).rename(str(f)))
    L = pd.concat(ls, axis=1, join="inner").mean(axis=1).rename("l").reset_index()
    L = L[L["date"].dt.year.between(2017, 2025)]
    t = L.groupby("ticker")["l"].mean()
    assert len(t) == 17, len(t)
    return float(t.mean())


def number_problems(vs: list, root: Path = ROOT) -> tuple[list, list]:
    """(расхождения, проверенные версии): М17 full манифеста версии с ролью против независимого пересчёта из её файлов full."""
    bad, done = [], []
    for v in vs:
        if not v["r4"]["roles"]:
            continue
        files = [f for f in v["series"] if "full" in Path(f).name and "KAL." not in Path(f).name]
        got = indep_m17(files, root) if files else None
        if got is None:
            continue
        done.append((v["series_id"], v["kl"]))
        if not abs(v["numbers"]["m17_full"] - got) <= TOL:
            bad.append(f"{v['series_id']} {v['kl']}: М17 full манифеста {v['numbers']['m17_full']:.6f} ≠ пересчёт {got:.6f}")
    return bad, done


def mutate(d: dict, fn) -> dict:
    out = copy.deepcopy(d)
    fn(out)
    return out
