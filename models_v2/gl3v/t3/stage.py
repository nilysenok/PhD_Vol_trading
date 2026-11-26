"""T3, цикл 1: оркестратор ступеней. Регистрация (reestr.register) ДО расчёта; решения по R1/R2 карточки пишутся в jsonl.

Запуск: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.t3.stage <h> run <cfg> | commit <cfg> [cfg…] | show
Состояние цепочки: docs/otchety/gl3v/T3/C1/chain_h<h>.json; решения: decisions_h<h>.jsonl (только дополняется).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t3 import core, eng, keys, post

DOC = core.ROOT / "docs/otchety/gl3v/T3/C1"
CODE = eng.code_sha(eng.__file__, core.__file__, post.__file__, __file__)
SEEDS3 = (42, 43, 44)
S1A = "T3.S1a.r2"  # S1a, пересчитанный движком eng (побитно равен прежнему файлу core, id — по новому коду)


def nan_of(s):  # S2c: родные NaN вместо медианной подстановки
    return {**s, "feat": s["feat"].replace("_med", "_nan")}


def upd(**kw):
    return lambda s: {**s, **kw}


# cfg: (операция над спецификацией, seeds, правило, solo-база: None = S1a | имя cfg, комментарий)
CFGS = {
    "S0": (upd(boost="dart"), (42,), None, None, "воспроизведение: dart, json, медиана, D-деление, 1 seed"),
    "S1a": (lambda s: s, SEEDS3, "R1", None, "gbdt + ES(50) по l2(ln) на блоке Y-1"),
    "S1b": (upd(metric="qlike"), SEEDS3, "R2", None, "как S1a, метрика ES — QLIKE на уровне exp(ŷ)"),
    "S1d": (upd(esy=2), SEEDS3, "R2", None, "как S1a, ES-блок два года, fit ≤ Y-3 (Y=2017 — как S1a)"),
    "S1e": (None, (42,), "R2", None, "dart, n из {50,100,200,400,n_json} по QLIKE на блоке Y-1"),
    "S2a": (upd(feat="pit_med"), SEEDS3, "R1", None, "матрица PIT v3 с теми же 234 именами, медиана"),
    "S2b": (upd(feat="pitds_med"), SEEDS3, "R2", "S2a", "S2a + 8 столбцов days_since (242 признака)"),
    "S2c": (nan_of, SEEDS3, "R1c", None, "родные NaN вместо подстановки"),
    "S5a": (upd(split="P"), SEEDS3, "R1", None, "P-деление: очистка по t⁺"),
    "S5b": (upd(split="P", refit=1.0), SEEDS3, "R2", "S5a", "S5a + дообучение на t⁺ ≤ 31.12.(Y-1), n = best_iteration"),
    "S5c": (upd(split="P", refit=1.1), SEEDS3, "R2", "S5a", "S5a + дообучение, n = ⌈1,1·best_iteration⌉"),
}


def paths(h):
    return DOC / f"chain_h{h}.json", DOC / f"decisions_h{h}.jsonl"


def chain_get(h) -> dict:
    p, _ = paths(h)
    if p.exists():
        return json.loads(p.read_text())
    return {"spec": eng.mk(), "base_cfg": S1A, "k": None, "accepted": []}


def chain_put(h, ch):
    paths(h)[0].write_text(json.dumps(ch, indent=1, ensure_ascii=False))


def is_registered(i, h) -> bool:
    return any(r["kind"] == "reg" and r["id"] == i and r["h"] == str(h) for r in reestr.read())


def d1_of(frames: dict) -> float:
    L = evalq.align(frames)
    return float(evalq.d1(L, list(frames), years=post.YEARS).mean())


def load_fc(cfg, h, seeds) -> dict:
    return {s: pd.read_parquet(eng.OUT / f"{cfg}.h{h}.s{s}.parquet") for s in seeds}


def ensure_run(cfg, spec, h, seeds, note, kind=None):
    """Регистрация (если нет) → расчёт → результат в реестр. Готовый ряд берётся с диска только при совпадении ключа (spec, HP, данные, код; Д5),
    иначе отказ (CacheKeyError). Возвращает True, если считал."""
    key, par = eng.spec_sha({**spec, "_k": kind}, h, seeds), core.load_params(h)
    leg = keys.legacy_keys(spec, kind, h, seeds, par)
    if (eng.OUT / f"{cfg}.h{h}.s{seeds[-1]}.parquet").exists():
        keys.check_cached(reestr.read(), cfg, h, key, CODE, leg, keys.json_matches(eng.OUT, cfg, h, seeds, spec, kind))
        return False
    if not is_registered(cfg, h):
        reestr.register(cfg, "T3", "1", "dev", CODE, eng.spec_sha({**spec, "_k": kind}, h, seeds), note, h=h)
    else:  # регистрация без результата (прерванный расчёт): ключ обязан совпасть
        keys.check_cached(reestr.read(), cfg, h, key, CODE, leg)
    fr = {}
    for s in seeds:
        p = eng.OUT / f"{cfg}.h{h}.s{s}.parquet"
        fr[s] = pd.read_parquet(p) if p.exists() else eng.run(cfg, spec, h, s, kind=kind)["fc"]
    reestr.record(cfg, d1_of(fr), h=h)
    return True


def ensure_s1e(cfg, spec, h):
    """S1e: ntrees из сетки; потолок — n_estimators json."""
    n_json = core.load_params(h)["n_estimators"]
    return {**spec, "boost": "dart", "ntrees": [50, 100, 200, 400, n_json]}


def k_base(ch) -> str:
    """Имя прогнозов базы цепочки с принятой поправкой K (K-прогнозы kstage: `T3.<K>` или `T3.<K>@c`); без K — база цепочки."""
    if not ch["k"]:
        return ch["base_cfg"]
    return f"T3.{ch['k']}" + ("" if ch["base_cfg"] == S1A else "@c")


def log(h, rec):
    with open(paths(h)[1], "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")


def verdict(rule, m):
    if rule == "R1":
        return "accept"
    if rule == "R1c":
        return "accept" if m["D1_cand"] <= 1.01 * m["D1_base"] else "reject"
    return "accept" if post.r2_pass(m) else "reject"


def run_cfg(h, name):
    op, seeds, rule, solo_base, note = CFGS[name]
    ch = chain_get(h)
    cfg = f"T3.{name}" if name != "S1a" else S1A
    spec_c = (ensure_s1e(cfg, ch["spec"], h) if name == "S1e" else op(ch["spec"])) if name != "S0" else op(eng.mk())
    spec_s = (ensure_s1e(cfg, eng.mk(), h) if name == "S1e" else op(eng.mk() if not solo_base else CFGS_SPEC(h, solo_base)))
    same = json.dumps(spec_c, sort_keys=True) == json.dumps(spec_s, sort_keys=True)
    cfg_c = cfg if same else cfg + "@c"
    ensure_run(cfg, spec_s, h, seeds, note + " [solo]" if not same else note)
    if not same:
        ensure_run(cfg_c, spec_c, h, seeds, note + " [цепочка]")
    if name in ("S0",):
        return
    out = {"cfg": name, "h": h, "rule": rule, "note": note}
    pairs = [("solo", cfg, S1A if not solo_base else f"T3.{solo_base}"), ("chain", cfg_c, ch["base_cfg"])]
    for lab, c, b in pairs:
        if b == c:
            continue
        m = post.compare(load_fc(b, h, SEEDS3 if b != "T3.S1e" else (42,)), load_fc(c, h, seeds), h)
        m["base"], m["cand"] = b, c
        m["verdict"] = verdict(rule, m)
        out[lab] = m
    out["cand_chain"] = cfg_c
    log(h, out)
    print(json.dumps(out, ensure_ascii=False, default=float, indent=1))


def CFGS_SPEC(h, name):
    return CFGS[name][0](eng.mk())


def commit(h, names):
    """Фиксация принятой ступени цепочки: из прошедших R2 одной ступени — наибольший эффект (tie-break < 0,5 % — проще)."""
    ch = chain_get(h)
    recs = [json.loads(x) for x in paths(h)[1].read_text().splitlines()]
    cands = []
    for n in names:
        r = [x for x in recs if x["cfg"] == n][-1]
        m = r.get("chain") or r["solo"]
        if m["verdict"] == "accept":
            cands.append((m["gain_pct"], n, r))
    if not cands:
        print("ни одна не принята:", names)
        ch["accepted"].append({"stage": names, "chosen": None})
    else:
        cands.sort(key=lambda t: -t[0])
        pick = cands[0]
        if len(cands) > 1 and cands[0][0] - cands[1][0] < 0.5:
            pick = min(cands[:2], key=lambda t: _cx(t[1]))
        n, r = pick[1], pick[2]
        ch["spec"] = CFGS[n][0](ch["spec"]) if n != "S1e" else ch["spec"]
        ch["base_cfg"] = r["cand_chain"]
        ch["accepted"].append({"stage": names, "chosen": n, "gain_pct": pick[0]})
        print("принята:", n, pick[0])
    chain_put(h, ch)


CX = {"S1b": 2, "S1d": 2, "S1e": 2, "S2b": 2, "S5b": 2, "S5c": 3}


def _cx(n):
    return CX.get(n, 1)


if __name__ == "__main__":
    hh, cmd = int(sys.argv[1]), sys.argv[2]
    if cmd == "run":
        for a in sys.argv[3:]:
            run_cfg(hh, a)
    elif cmd == "commit":
        commit(hh, sys.argv[3:])
    elif cmd == "show":
        print(json.dumps(chain_get(hh), ensure_ascii=False, indent=1))
