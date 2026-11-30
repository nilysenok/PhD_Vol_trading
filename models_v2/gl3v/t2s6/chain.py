"""T2S6: цепочка кандидатов устойчивости — лестницы независимо от базы до первого не прошедшего (50); сочетание K_m вершин принятых; решения (42) против базы `T2S4.Kc` + КЛ0.

Решение — по спецификации кандидата и ВСЕМ её зёрнам (61, № 221 а); запись один раз; регистрация — до расчёта и до решения. Кандидат с рамкой калибровки (`CB`) считается принятым только
при принятии КЛ3r по (24) на собственном ряде и (42). Показатели устойчивости (`ustoj.py`) правило (42) не меняют: вторичный ключ выбора рекомендованной при равенстве сложности (43).
Общие функции состояния лестниц и сочетаний — `t2s5.lad` (без шага S1: база уже одно зерно).
"""
from __future__ import annotations

from dataclasses import asdict

from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s5 import lad
from models_v2.gl3v.t2s5.case import Case
from models_v2.gl3v.t2s6 import cal, spec as S

load, dec, tips, base_raw, base_fin, dev_part, simple_key = lad.load, lad.dec, lad.tips, lad.base_raw, lad.base_fin, lad.dev_part, lad.simple_key


def cfg_of(C: Case, k: str):
    return C.cfg_of(k) if k in C.cand else lad.cfg_of(C, k)


def status(C: Case) -> list:
    """Строки по порядку: id, состояние (принята | не принята | к счёту | ждёт решения предыдущего | после остановки не считался | не требуется), решение."""
    d, out = dec(C), []
    for k in C.cand:
        if k in d:
            out.append({"id": k, "status": "принята" if d[k]["accepted"] else "не принята", "decision": d[k]})
        elif lad.stopped(C, k, d):
            out.append({"id": k, "status": "после остановки не считался"})
        else:
            ladd = C.ladder(C.cand[k][0])
            out.append({"id": k, "status": "к счёту" if all(p in d for p in ladd[:ladd.index(k)]) else "ждёт решения предыдущего"})
    for k in sorted((x for x in d if x.startswith("K")), reverse=True):
        out.append({"id": k, "status": "принята" if d[k]["accepted"] else "не принята", "decision": d[k]})
    nc = lad.next_combo(C, d)
    if nc:
        out.append({"id": nc["id"], "status": "к счёту"})
    elif lad.resolved(C, d) and not any(x.startswith("K") for x in d) and len(tips(C, d)) < 2:
        out.append({"id": "K", "status": "не требуется (принятых измерений меньше двух)"})
    return out


def next_ids(C: Case) -> list:
    return [r["id"] for r in status(C) if r["status"] == "к счёту"]


def raw_of(C: Case, k: str, window: str = "dev") -> list:
    """Кадры ряда: dev — шаги 2017–2021; full — плюс добавка 2022–2025 (только принятые). `CB` — ряд базы (все годы одним файлом, обрезка по окну)."""
    cfg = cfg_of(C, k)
    if k in C.reuse:
        fr = sel.raw_frames([[p] for p in C.reuse[k]], C.h)
        return fr if window == "full" else dev_part(fr)
    return sel.raw_frames([[a] + ([b] if window == "full" else []) for a, b in zip(C.files(k, "dev", cfg.seeds), C.files(k, "add", cfg.seeds))], C.h)


def fin_of(C: Case, k: str, window: str = "dev") -> list:
    return cal.final_frames(raw_of(C, k, window), dec(C)[k]["pick"], C.rid(k), C.h)


def decide(C: Case, k: str) -> dict:
    """Решение (42) для кандидата k: только в состоянии «к счёту», при регистрации всех пар и готовом ряде dev; запись один раз."""
    row = next((r for r in status(C) if r["id"] == k), None)
    if row is None or row["status"] != "к счёту":
        raise SystemExit(f"{k}: решение недопустимо (состояние: {row['status'] if row else 'нет такой'}) — ничего не записано")
    cfg, d0 = cfg_of(C, k), dec(C)
    miss = [i for i in C.need_ids(k, cfg) if i not in reg.have(C.h)]
    files = C.reuse[k] if k in C.reuse else C.files(k, "dev", cfg.seeds)
    if miss or not all(p.exists() for p in files):
        raise SystemExit(f"{k}: не зарегистрировано {miss} или нет ряда — ничего не записано")
    raw = raw_of(C, k, "dev")
    if len(raw) != len(cfg.seeds):
        raise SystemExit(f"{k}: кадров {len(raw)}, зёрен {len(cfg.seeds)} — решение по спецификации идёт по всем зёрнам (№ 221 а)")
    bf, only = dev_part(base_fin(C)), S.only_rail(cfg)
    rows, pick = cal.rows_dev(raw, C.rid(k), C.h, only)
    cand = cal.final_frames(raw, pick, C.rid(k), C.h)
    ni = sel.ni(cand, bf, C.h)
    d = {"id": k, "cfg": asdict(cfg), "tips": (lad.next_combo(C, d0) or {}).get("tips") if k.startswith("K") else None, "pick": pick, "cal_rows": rows, "ni": ni,
         "steady": sel.steadiness(cand, bf, C.h), "dev": sel.m17_pair(raw, cand, C.h, "dev"), "accepted": bool(ni["accepted"]) and (not only or pick == cal.VARIANT)}
    d["kl0"] = sel.ni(cal.final_frames(raw, "KL0", C.rid(k), C.h), bf, C.h) if pick != "KL0" else None
    d["series_sha"] = reg.sha_files(files)
    reg.save_decision(C.decisions, d)
    return d


def complexity(C: Case, k: str) -> dict:
    """(43): `CB` — ряд базы (те же модели); прочие — по мета их рядов (`t2s5.lad.complexity`)."""
    return lad.complexity(C, "REC" if k in C.reuse else k)


def recommended(C: Case, cx: dict, us: dict) -> str:
    """Простейшая по (43) среди принятых и действующей («REC»); при равной сложности — меньший разброс по зёрнам u1, затем худший год u2; при полном равенстве остаётся действующая."""
    ok = [r["id"] for r in status(C) if r["status"] == "принята"]
    return min(["REC"] + ok, key=lambda k: (simple_key(cx[k]), us[k]["u1"], us[k]["u2"], k != "REC")) if ok else "REC"
