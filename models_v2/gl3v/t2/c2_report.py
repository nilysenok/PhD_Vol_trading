"""Отчёт T2 цикла 2: docs/otchety/gl3v/T2/C2/C2_DEV.md из готовых рядов, decisions_c2_h<h>.json и реестра.

CLI: python3 -m models_v2.gl3v.t2.c2_report            — пишет отчёт (ряды только читает);
     python3 -m models_v2.gl3v.t2.c2_report --check    — ничего не пишет: порядок «регистрация → расчёт», scope dev, пересчёт решений
                                                          по рядам, пересборка отчёта и сверка с файлом.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t2 import c2_chain as K, core, rule, store
from models_v2.gl3v.t2.c2_spec import ORDER

DOC = core.ROOT / "docs/otchety/gl3v/T2/C2"
OUT = DOC / "C2_DEV.md"
HS = (1, 5, 22)
STAGES = (("F", "F"), ("M", "M"), ("T", "T"), ("L", "L"))
YEARS = rule.YEARS


def stage_ids(h: int) -> dict:
    """{стадия: {имя кандидата: id}} в порядке цепочки."""
    ms = ORDER["M"] if h == 22 else ()
    ts = ORDER["T"] if h != 1 else ("Trel",)
    return {"F": {n: K.cid(n) for n in ORDER["F"]}, "M": {n: K.cid(n) for n in ms}, "T": {n: K.cid(n) for n in ts},
            "L": {n: K.cid(f"L-{n}") for n in ORDER["L"]}}


def load(h: int, id_: str, keys) -> dict:
    seeds = tuple(s for s in (42, 43, 44) if store.path(id_, h, s).exists())
    return {s: store.load(id_, h, s, keys) for s in seeds}


def d1_stats(ser: dict) -> tuple:
    d1 = list(rule.d1_seed(ser).values())
    Ls = [evalq.align({"m": d[["date", "ticker", "rv", "f"]]}) for d in ser.values()]
    d2 = float(np.mean([evalq.d2(L, ["m"], YEARS)["m"] for L in Ls]))
    yr = pd.concat([evalq.by_year(L, ["m"])["m"] for L in Ls], axis=1).mean(axis=1)
    return float(np.mean(d1)), float(np.std(d1, ddof=1)) if len(d1) > 1 else float("nan"), d2, yr


def replay(h: int, ch: K.C2, keys) -> list:
    """Пересчёт решений правилом по рядам: [(стадия, записанный победитель, пересчитанный)]; прежняя ступень — принятый ряд."""
    out, sid = [], K.BASE_ID[h]
    prev = load(h, sid, keys)
    for st, _ in STAGES:
        ids = stage_ids(h)[st]
        if st not in ch.dec or not ids:
            continue
        cands = {n: load(h, i, keys) for n, i in ids.items() if store.exists(i, h)}
        if st == "T" and "T_cond_v" in ch.dec and not ch.dec["T_cond_v"]["ok"]:
            cands.pop("Tavg", None)
        win, _, _ = rule.choose(ORDER[st], prev, cands, h, 1.0)
        out.append((st, ch.dec[st]["winner"], win))
        if win:
            prev = cands[win]
    return out


def section(h: int, ch: K.C2, keys) -> list:
    base_id = K.BASE_ID[h]
    base = load(h, base_id, keys)
    b1, bsd, b2, byr = d1_stats(base)
    out = [f"## h = {h}", "", f"База — итог цикла 1 (`{base_id}`): D1_dev {b1:.4f}. Положительный «к базе» — лучше. A1–A7 — по порядку (1 — выполнено); «принята» — правило карточки.", "",
           "| id | D1 | sd | D2 | 2017 | 2018 | 2019 | 2020 | 2021 | к базе, % | к предыдущей, % | p NW | A1–A7 | принята | деревья по шагам |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
           f"| {base_id} (база) | {b1:.4f} | {bsd:.4f} | {b2:.4f} | " + " | ".join(f"{byr.loc[y]:.4f}" for y in YEARS) + " | 0 | — | — | — | — | " +
           str([int(v) for v in base[42].groupby('step')['trees'].first()]) + " |"]
    for st, ids in stage_ids(h).items():
        d = ch.dec.get(st, {})
        for n, i in ids.items():
            if not store.exists(i, h):
                continue
            ser = load(h, i, keys)
            d1, sd, d2, yr = d1_stats(ser)
            r = d.get("vs_prev", {}).get(n)
            acc = "да" if d.get("winner") == n else "нет"
            out.append(f"| {i} | {d1:.4f} | {sd:.4f} | {d2:.4f} | " + " | ".join(f"{yr.loc[y]:.4f}" for y in YEARS) +
                       f" | {evalq.rel_adv(d1, b1):+.2f} | " + (f"{r['gain_pct']:+.2f} | {r['p_nw1']:.3f} | {''.join(str(int(v)) for v in r['A'].values())}" if r else "— | — | —") +
                       f" | {acc if r else '—'} | {[int(v) for v in ser[42].groupby('step')['trees'].first()]} |")
    cv = ch.dec.get("T_cond_v")
    if cv:
        c = cv["vs_Km"]
        out += ["", f"Условие (v) для Tavg (против контроля K-m = {K.cid('Km')}): выигрыш {c['gain_pct']:+.2f} %, A1–A7 {''.join(str(int(v)) for v in c['A'].values())}, p NW {c['p_nw1']:.3f} → "
                f"{'выполнено' if cv['ok'] else 'не выполнено, Tavg исключён'}."]
    return out + [""] + controls(h, ch, keys, base)


def controls(h: int, ch: K.C2, keys, base: dict) -> list:
    fz = ch.dec.get("FREEZE")
    out = [f"### h = {h}: итог, по годам, по бумагам, контроли", ""]
    if not fz:
        return out + ["FREEZE ещё нет.", ""]
    fin = load(h, fz["final_id"], keys)
    Lm, _ = rule._align_pair(base, fin)
    by = evalq.by_year(Lm, ["prev", "new"]).loc[list(YEARS)]
    tk = evalq.by_ticker(Lm, ["prev", "new"], YEARS)
    out += [f"Итог (FREEZE): `{fz['final_id']}`, спецификация {json.dumps(fz['spec'], ensure_ascii=False, sort_keys=True)}; sha параметров {fz['spec_sha'][:12]}, sha кода {fz['code_sha'][:12]}.", "",
            "| год | база | итог | итог к базе, % |", "|---|---|---|---|"]
    out += [f"| {y} | {r['prev']:.4f} | {r['new']:.4f} | {evalq.rel_adv(float(r['new']), float(r['prev'])):+.2f} |" for y, r in by.iterrows()]
    out += ["", f"По бумагам (пул dev, среднее 3 зёрен): итог лучше базы у {int((tk['new'] < tk['prev']).sum())} из {len(tk)} бумаг.", "", "| бумага | база | итог | итог к базе, % |", "|---|---|---|---|"]
    out += [f"| {t} | {r['prev']:.4f} | {r['new']:.4f} | {evalq.rel_adv(float(r['new']), float(r['prev'])):+.2f} |" for t, r in tk.iterrows()]
    d1f = rule.d1_seed(fin)
    ka = store.path("T2-K-a", h, 42)
    ctl = [f"- K-a (константа, ряд цикла 1): D1 {np.mean(list(rule.d1_seed({42: store.load('T2-K-a', h, 42, keys)}).values())):.4f}" if ka.exists() else "- K-a: ряда нет"]
    kv = K.cid("Kv")
    if store.exists(kv, h):
        sv = load(h, kv, keys)
        c = rule.compare(sv, fin, h, 1.0)
        ctl.append(f"- K-v (8 входов, итоговая схема): D1 {np.mean(list(rule.d1_seed(sv).values())):.4f}; итог к K-v {c['gain_pct']:+.2f} %, A1–A7 {''.join(str(int(v)) for v in c['A'].values())}, p NW {c['p_nw1']:.3f}")
    km = K.cid("Km")
    if store.exists(km, h):
        ctl.append(f"- K-m (постоянный множитель S4 над входом стадии T): D1 {np.mean(list(rule.d1_seed(load(h, km, keys)).values())):.4f}")
    f = store.OUT / f"kb_c2_h{h}.json"
    if f.exists():
        kb = json.loads(f.read_text())
        ctl.append(f"- K-b ({kb['n']} перестановок): D1 наблюдаемый (зерно 42) {kb['d1_obs']:.4f}; перестановки min {min(kb['d1_perm']):.4f}, среднее {np.mean(kb['d1_perm']):.4f}; p = {kb['p']:.4f}"
                   f" ({'признаки несут информацию, p ≤ 0,05' if kb['p'] <= 0.05 else 'утверждение «признаки несут информацию» не делается'})")
    return out + ["", "Контроли:", ""] + ctl + [f"- sd D1 по зёрнам итога: {np.std(list(d1f.values()), ddof=1):.4f}", ""]


def build(keys_by_h: dict, chs: dict) -> str:
    head = ["# C2_DEV — T2 (XGBoost), цикл 2, dev 2017–2021 (шкала О, QLIKE; среднее 3 зёрен; до аудита; разработка — потолок)", "",
            f"Карточка `C2_CARD.md` sha256 {hashlib.sha256(K.CARD.read_bytes()).hexdigest()}; реестр — строки `T2-C2-*`; ряды — `data/regen/gl3v/T2/T2-C2-*`. "
            "Использование full цикла 1 — только как просмотр для диагностики (карточка разд. 1), на выбор не влияло.", ""]
    body = [ln for h in HS for ln in section(h, chs[h], keys_by_h[h])]
    return "\n".join(head + body) + "\n"


def check(chs: dict, keys_by_h: dict) -> list:
    """Нарушения: порядок регистрация → ряд, scope, пересчёт решений."""
    bad = []
    rows = [r for r in reestr.read() if r["team"] == "T2" and r["cycle"] == "2" and r["kind"] == "reg"]
    for r in rows:
        files = sorted(store.OUT.glob(f"{r['id']}_h{r['h']}_s*.parquet"))
        if files and dt.datetime.fromisoformat(r["time"]).timestamp() > min(f.stat().st_mtime for f in files) + 1:
            bad.append(f"{r['id']} h={r['h']}: регистрация позже ряда")
    for h in HS:
        for ids in stage_ids(h).values():
            for i in ids.values():
                for s in (42, 43, 44):
                    if store.path(i, h, s).exists():
                        d = pd.read_parquet(store.path(i, h, s), columns=["date", "step"])
                        if pd.to_datetime(d["date"]).max() > core.DEV_END or sorted(d["step"].unique()) != list(core.YEARS):
                            bad.append(f"{i} h={h} s={s}: scope")
        for st, rec, new in replay(h, chs[h], keys_by_h[h]):
            if rec != new:
                bad.append(f"h={h} стадия {st}: записано {rec}, пересчитано {new}")
    print(f"строк реестра T2-C2: {len(rows)}")
    return bad


def main() -> int:
    chs = {h: K.C2(h) for h in HS}
    keys_by_h = {h: chs[h].keys for h in HS}
    if "--check" in sys.argv:
        bad = check(chs, keys_by_h)
        doc = build(keys_by_h, chs)
        if not OUT.exists() or OUT.read_text() != doc:
            bad.append("отчёт расходится с пересборкой")
        print("OK" if not bad else "\n".join(bad))
        return 1 if bad else 0
    OUT.write_text(build(keys_by_h, chs))
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
