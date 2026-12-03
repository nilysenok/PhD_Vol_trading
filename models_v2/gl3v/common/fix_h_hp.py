"""Р12-R13 (Ж-326): гиперпараметры точных версий XGBoost и LightGBM на трёх горизонтах — в манифесте (`versions[].hp`) и в плане.

Числа не вписаны в код: каждое читается из файла-источника, его путь и sha пишутся в блок. Источники по версиям:
- XGBoost — `hp` из служебного файла ряда версии (`data/regen/gl3v/T2/T2S5.S1_h1_{dev,add}_s42.json`, `U/T2S2/D1_h5.json`, `U/T2S4/Kc_h22.json`; решения листов T2 S2, S4, S5);
- LightGBM — json диссертации `moex_volatility/models/lightgbm/params_h<h>.json` (основа `make_params`) и `hp` / `hp_by_year` спецификации цепочки цикла 2 (`T3/C2/chain_h1.json`, `chain_h22.json`; решения листов T3 C2, C3, C5);
  h5 `T3S2.R2` — спецификация строится кодом из HP шага 2022 состояния L4 (`S2_CARD.md`, кандидат H1), в файлах ряда хранится только `params_sha`; HP по годам лежат в метаданных `data/regen/gl3v/U/Us.L4.h5.s{42,43,44}.json` (`spec.hp_by_year`), в манифест не переносятся.
Нет файла или ключа — поле `None` и причина в `note`; значение не выдумывается. Только чтение.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..m7z import frz
from . import fix_h_src as S

PARAMS = S.ROOT / "moex_volatility/models/lightgbm"
T3 = S.DOCS / "T3"
# series_id → ("xgb", [файлы с ключом hp]) | ("lgb", файл спецификации цепочки | None, пояснение)
SRC = {
    "T2S5.S1": ("xgb", [S.DATA / "T2/T2S5.S1_h1_dev_s42.json", S.DATA / "T2/T2S5.S1_h1_add_s42.json"]),
    "T2S2.D1": ("xgb", [S.DATA / "U/T2S2/D1_h5.json"]),
    "T2S4.Kc": ("xgb", [S.DATA / "U/T2S4/Kc_h22.json"]),
    "T3c5.F2f": ("lgb", T3 / "C2/chain_h1.json", "спецификация цепочки h1 (`t3c5.fit`: `chain_h1.json`)"),
    "T3S2.R2": ("lgb", None, "HP по годам в манифест не перенесены (`hp_by_year` = null; в служебных файлах ряда только `params_sha`), значения лежат в метаданных: `data/regen/gl3v/U/Us.L4.h5.s{42,43,44}.json`, ключ `spec.hp_by_year` (у трёх зёрен одинаков; годы 2018–2026); для `T3S2.R2` (кандидат H1 `S2_CARD.md`) все годы 2017–2026 заменены записью 2022 (`t3s2/spec.py::spec_of`, hp = common). `params` в этом блоке — база `params_h5.json` (в ней boosting_type = dart); при обучении она перекрыта (`t3/eng.py::_params`, `t3/core.py::make_params`): boosting_type = gbdt (`spec.boost`); learning_rate, num_leaves, min_child_samples, colsample_bytree, subsample, subsample_freq (в базе его нет), reg_alpha, reg_lambda — из записи 2022; random_state = зерно, n_jobs = 1, deterministic, force_row_wise; не перекрыты max_depth, min_split_gain, n_estimators (потолок: число деревьев задаёт ранняя остановка), verbosity. Итоговая таблица — `docs/plany/lg5_tochnaya/VOSSTANOVLENIE.md`, разд. 2"),
    "T3c3.F3": ("lgb", T3 / "C2/chain_h22.json", "спецификация цепочки h22 (`t3c3.fit.noes_spec`: `chain_h22.json`, число деревьев = `n_estimators` из json диссертации)"),
}


def _load(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if Path(p).exists() else None


def block(v: dict) -> dict:
    """Блок `hp` точной версии: {id, h, params, hp_by_year, sources {путь: sha}, note}. Источник не найден — `None` и причина в `note`."""
    sid, h = v["series_id"], v["h"]
    src = SRC.get(sid)
    out = {"id": sid, "h": h, "model": v["model"], "params": None, "hp_by_year": None, "sources": {}, "note": ""}
    if src is None:
        out["note"] = "нет источника: версия не в таблице источников HP (fix_h_hp.SRC)"
        return out

    def add(p: Path) -> None:
        if Path(p).exists():
            try:
                k = frz.rel(p)
            except ValueError:  # файл вне репозитория (тест) — путь как есть
                k = str(p)
            out["sources"][k] = frz.sha_of(p)

    if src[0] == "xgb":
        got = []
        for p in src[1]:
            d = _load(p)
            if d is not None and isinstance(d.get("hp"), dict):
                got.append((p, d["hp"]))
                add(p)
        if not got:
            out["note"] = "нет источника: в служебных файлах ряда нет ключа hp"
        elif any(g[1] != got[0][1] for g in got):
            out["note"] = "нет единого источника: hp в служебных файлах ряда расходятся"
        else:
            out["params"] = got[0][1]
            out["note"] = "hp из служебного файла ряда версии (решение листа T2)"
        return out
    pf = PARAMS / f"params_h{h}.json"
    base = _load(pf)
    if base is not None:
        out["params"] = base
        add(pf)
    spec = _load(src[1]) if src[1] else None
    if spec is not None:
        add(src[1])
        sp = spec["spec"]
        out["hp_by_year"] = sp.get("hp_by_year") or None
        out["spec_hp"] = sp.get("hp") or {}
        out["spec"] = {k: sp.get(k) for k in ("boost", "feat", "split", "esy", "metric", "ntrees", "refit")}
    if src[1] is None:  # спецификация строится кодом, значения HP — в метаданных `Us.L4`: пояснение полное
        out["note"] = src[2]
    else:
        out["note"] = (f"основа — json диссертации (`{pf.name}`), при обучении поверх неё: boosting_type = spec.boost, random_state = зерно, n_jobs = 1, deterministic, force_row_wise (`t3.core.make_params`); "
                       f"{src[2]}") + ("" if spec is not None else "; файла спецификации нет")
    if base is None:
        out["note"] = "нет источника: json диссертации отсутствует; " + out["note"]
    return out


def attach(pl: dict) -> None:
    """Блок `hp` — у точных версий XGBoost и LightGBM (роль `exact`) плана горизонта."""
    for team in ("T2", "T3"):
        for v in (pl["teams"].get(team) or {"versions": []})["versions"]:
            if v["role"] == "exact":
                v["hp"] = block(v)


def check(fz: dict) -> list:
    """Красное: источник HP изменён или исчез после заморозки (манифест без `hp` — выпуск до R13 — не проверяется)."""
    red = []
    for v in fz.get("versions", []):
        for f, s in ((v.get("hp") or {}).get("sources") or {}).items():
            if not (S.ROOT / f).exists() or frz.sha_of(S.ROOT / f) != s:
                red.append(f"{v['team']} {v['series_id']}: источник HP {f} изменён или отсутствует")
    return red


def lines(pl: dict) -> list:
    """Строки для `--plan`: HP точных версий (имя → значение) и источник."""
    out = []
    for team in ("T2", "T3"):
        for v in (pl["teams"].get(team) or {"versions": []})["versions"]:
            hp = v.get("hp")
            if hp:
                n = len(hp["params"] or {})
                out.append(f"  HP точной {v['series_id']} h{v['h']}: параметров {n}; по годам {'есть' if hp['hp_by_year'] else 'нет'}; {hp['note']}")
    return out
