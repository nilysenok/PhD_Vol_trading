"""Цепочка T2 цикла 1: X0b → X1a → X1d → X2a → X2b → X3 → X4 → X6 → X5 → «по одному» → контроли; один процесс на горизонт.

CLI: python3 -m models_v2.gl3v.t2.chain --h {1,5,22} [--upto X2b]. Регистрация строки (id, h) — до расчёта; перезапуск
продолжает с готовых рядов (кэш на диске). Расхождение sha кода с зарегистрированным — отказ (нужен новый id).
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t2 import core, ctrl, ctx as C, level, rule, search, steps, store
from models_v2.gl3v.t2.spec import SEEDS, Spec

DOCS = core.ROOT / "docs/otchety/gl3v/T2/C1"
X0B = Spec(feat="x0", split="diss")  # X0 на dev-ключах, 3 зерна (generic-путь, побитно == X0 s42)
X1A = Spec(feat="mix", split="diss")


def jdump(obj) -> str:
    def d(o):
        if hasattr(o, "item"):
            return o.item()
        return str(o)
    return json.dumps(obj, indent=1, sort_keys=True, default=d)


class Chain:
    def __init__(self, h: int, rev: str = ""):
        """rev — ревизия цепочки (№ 213): ступени от X4 и далее пересчитываются под ids с суффиксом `.<rev>`, решения — в
        decisions_h<h>.<rev>.json; ступени до X3 берутся из готовых рядов прежних ids (их спецификация не менялась)."""
        self.h, self.cx, self.keys = h, {}, None
        self.sfx = f".{rev}" if rev else ""
        self.dec_path = store.OUT / f"decisions_h{h}{self.sfx}.json"
        self.dec = json.loads(self.dec_path.read_text()) if self.dec_path.exists() else {}

    def ctx(self, sp: Spec):
        k = (sp.feat, sp.extra, sp.cols8)
        if k not in self.cx:
            self.cx[k] = C.Ctx(self.h, *k)
            if self.keys is None:
                c = self.cx[k]
                self.keys = pd.DataFrame({"date": pd.to_datetime(c.date), "ticker": c.ticker})[np.isin(c.year, core.YEARS)]
            assert self.cx[k].n == len(self.cx[next(iter(self.cx))].date)
        return self.cx[k]

    def reg(self, id_: str, sp: Spec, note: str = "", **extra) -> None:
        rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == id_ and r["h"] == str(self.h)]
        if rows:
            if rows[0]["code_sha"] != steps.code_sha():
                raise RuntimeError(f"{id_} h={self.h}: код изменён после регистрации — нужен новый id (новая строка реестра)")
            return
        reestr.register(id_, "T2", "1", "dev", steps.code_sha(), sp.sha(seeds=list(SEEDS), **extra), note=note, h=self.h)

    def record(self, id_: str, value: float) -> None:
        if not any(r["kind"] == "res" and r["id"] == id_ and r["h"] == str(self.h) for r in reestr.read()):
            reestr.record(id_, value, h=self.h)

    def produce(self, id_: str, sp: Spec, fn, seeds=SEEDS, note: str = "", **extra) -> dict:
        self.ctx(sp)
        if store.exists(id_, self.h, seeds):  # готовый ряд под тем же id обязан быть той же спецификации (Д5), иначе — новый id
            old = json.loads(store.meta_path(id_, self.h).read_text()).get("spec")
            if old is not None and old != sp.d():
                raise RuntimeError(f"{id_} h={self.h}: готовый ряд посчитан по другой спецификации {old} ≠ {sp.d()} — нужен новый id (--rev)")
        if not store.exists(id_, self.h, seeds):  # готовые ряды считаны под записанным в мете sha; без них — регистрация до расчёта
            self.reg(id_, sp, note, **extra)
        for s in seeds:
            if not store.path(id_, self.h, s).exists():
                t0 = time.time()
                df = fn(s)
                store.save(id_, self.h, s, df, steps.code_sha(), sp.d(), time.time() - t0)
                print(f"[{time.strftime('%H:%M:%S')}] h={self.h} {id_} seed={s} {time.time() - t0:.0f}s trees={df.groupby('step')['trees'].first().tolist()}", flush=True)
        ser = {s: store.load(id_, self.h, s, self.keys) for s in seeds}
        d1 = rule.d1_seed(ser)
        self.record(id_, float(np.mean(list(d1.values()))))
        print(f"h={self.h} {id_} D1_dev seeds={ {s: round(v, 5) for s, v in d1.items()} } mean={np.mean(list(d1.values())):.5f}", flush=True)
        return ser

    def cfg(self, id_: str, sp: Spec, note: str = "") -> dict:
        cx = self.ctx(sp)
        return self.produce(id_, sp, lambda s: steps.run_config(cx, sp, s), note=note)

    def save_dec(self) -> None:
        self.dec_path.write_text(jdump(self.dec))

    def decide(self, stage: str, names: tuple, prev: dict, cands: dict, thr: float, mandatory: bool = False) -> str | None:
        win, vs_prev, vs_win = rule.choose(names, prev, cands, self.h, thr)
        self.dec[stage] = {"winner": win, "vs_prev": vs_prev, "vs_winner": vs_win, "thr": thr,
                           "winner_alt_a6": rule.winner_alt(names, vs_prev)}  # A6 в толковании «медиана F / медиана RV» (справочно)
        self.save_dec()
        if self.dec[stage]["winner_alt_a6"] != win:
            print(f"h={self.h} {stage}: РЕШЕНИЕ ЗАВИСИТ ОТ ТОЛКОВАНИЯ A6: основное {win}, «медиана F / медиана RV» {self.dec[stage]['winner_alt_a6']}", flush=True)
        for n, r in vs_prev.items():
            print(f"h={self.h} {stage} {n}: gain={r['gain_pct']:.2f}% thr={r['thr']:.2f} A={ {k: int(v) for k, v in r['A'].items()} } pass={r['pass']}", flush=True)
        print(f"h={self.h} {stage} -> {win}", flush=True)
        return win

    def report_only(self, stage: str, prev: dict, new: dict, thr: float = 0.0) -> None:
        r = rule.compare(prev, new, self.h, thr)
        self.dec[stage] = {"winner": "принята (обязательная)", "vs_prev": {stage: r}, "mandatory": True}
        self.save_dec()
        print(f"h={self.h} {stage} (обязательная) gain={r['gain_pct']:.2f}% p_nw1={r['p_nw1']:.3f}", flush=True)

    # ---------------- ступени ----------------
    def run(self, upto: str = "END") -> None:
        h = self.h
        x0 = self.cfg("T2-X0b", X0B, "X0 на dev-ключах, 3 зерна (generic-путь); сверка с T2-X0 s42 — побитно")
        sp, ser, sid = X1A, self.cfg("T2-X1a", X1A, "X1a: PIT внешние, NaN родные"), "X1a"
        self.report_only("X1a", x0, ser)
        if upto == "X1a":
            return
        sp1 = replace(sp, extra=True)
        s1 = self.cfg("T2-X1d", sp1, "X1d: +rv_w0, rv_m0")
        if self.decide("X1d", ("X1d",), ser, {"X1d": s1}, 0.5):
            sp, ser, sid = sp1, s1, "X1d"
        spa = replace(sp, split="p1")
        sa = self.cfg("T2-X2a", spa, "X2a: очистка t⁺, ES на блоке Y−1 (обязательная)")
        self.report_only("X2a", ser, sa)
        sp, ser, sid = spa, sa, "X2a"
        spb = replace(sp, split="p0")
        sb = self.cfg("T2-X2b", spb, "X2b: X2a + дообучение на t⁺ ≤ 31.12.(Y−1)")
        if self.decide("X2b", ("X2b",), ser, {"X2b": sb}, 0.5):
            sp, ser, sid = spb, sb, "X2b"
        if upto == "X2b":
            return self.freeze(sp, sid)
        sp, ser, sid = self.stage_x3(sp, ser, sid)
        sp, ser, sid = self.stage_x4(sp, ser, sid)
        sp, ser, sid = self.stage_x6(sp, ser, sid)
        sp, ser, sid = self.stage_x5(sp, ser, sid)
        self.freeze(sp, sid)

    def stage_x3(self, sp, ser, sid):
        base = replace(sp, split="p0")
        specs = {"X3c": replace(base, trees="es1000"), "X3a": replace(base, trees="blk_med"), "X3b": replace(base, trees="blk_arg")}
        notes = {"X3c": "потолок 1000, ES на Y−1, дообучение", "X3a": "медиана best_iter по блокам", "X3b": "argmin средней кривой по блокам"}
        cands = {n: self.cfg(f"T2-{n}", s, notes[n]) for n, s in specs.items()}
        w = self.decide("X3", rule.ORDER["X3"], ser, cands, 1.0)
        return (specs[w], cands[w], w) if w else (sp, ser, sid)

    def stage_x4(self, sp, ser, sid):
        # разбиение и дообучение — те, что приняла цепочка (X2a: p1; дообучение — только если принято X2b/X3), не принудительно (№ 213)
        base = replace(sp, trees=sp.trees if sp.trees != "es_json" else "es1000")
        cx = self.ctx(base)
        a = replace(base, hp="h0")
        s = self.sfx
        b, br = replace(base, hp="x4b", hp_ref=f"T2-X4b{s}"), replace(base, hp="x4b", hp_ref=f"T2-X4b-R{s}")
        sa = self.cfg(f"T2-X4a{s}", a, "фикс. HP-H0, число деревьев по принятой схеме X3")
        self.reg(f"T2-X4b{s}", b, "LHS-40 seed 42, 40→15→6 по блокам", cube_seed=42)
        self.reg(f"T2-X4b-R{s}", br, "повтор куба seed 43", cube_seed=43)
        tb, tr_ = search.run(cx, base, f"T2-X4b{s}", 42), search.run(cx, base, f"T2-X4b-R{s}", 43)
        sb = self.produce(f"T2-X4b{s}", b, lambda s_: steps.run_config(cx, b, s_), cube_seed=42)
        sr = self.produce(f"T2-X4b-R{s}", br, lambda s_: steps.run_config(cx, br, s_), cube_seed=43)
        ys = [str(y) for y in core.YEARS]
        gi = 100.0 * (1.0 - np.mean([tb[y]["mean_loss"] for y in ys]) / np.mean([tb[y]["h0_loss"] for y in ys]))
        d_b, d_r = np.mean(list(rule.d1_seed(sb).values())), np.mean(list(rule.d1_seed(sr).values()))
        stab = 100.0 * abs(d_b - d_r) / ((d_b + d_r) / 2.0)
        cond = {"i_internal_gain_pct": gi, "ii_stability_pct": stab, "iii_edge_share": float(np.mean([tb[y]["edge_share"] for y in ys])),
                "iii_edge_share_R": float(np.mean([tr_[y]["edge_share"] for y in ys])), "ok": bool(gi >= 1.0 and stab <= 1.0)}
        cands = {"X4a": sa, **({"X4b": sb} if cond["ok"] else {})}
        w = self.decide("X4", rule.ORDER["X4"], ser, cands, 1.0)
        self.dec["X4"]["x4b_conditions"] = cond
        self.dec["X4"]["x4b_vs_prev"] = rule.compare(ser, sb, self.h, 1.0)
        self.dec["X4"]["x4br_vs_prev"] = rule.compare(ser, sr, self.h, 1.0)
        self.save_dec()
        print(f"h={self.h} X4b conditions {cond}", flush=True)
        return ({"X4a": a, "X4b": b}[w], cands[w], w + s) if w else (sp, ser, sid)

    def stage_x6(self, sp, ser, sid):
        specs = {"X6a": replace(sp, target="rel")}
        if self.h != 1:
            specs["X6b"] = replace(sp, target="avg")
        notes = {"X6a": "цель ln RV − ln rv_m0, прогноз rv_m0·exp(ŷ)", "X6b": "цель ln среднего RV [t+1, t+h], оценка на О"}
        cands = {n: self.cfg(f"T2-{n}{self.sfx}", s, notes[n]) for n, s in specs.items()}
        w = self.decide("X6", rule.ORDER["X6"], ser, cands, 1.0)
        return (specs[w], cands[w], w + self.sfx) if w else (sp, ser, sid)

    def stage_x5(self, sp, ser, sid):
        cx = self.ctx(sp)
        raw = {s: pd.read_parquet(store.path(f"T2-{sid}", self.h, s)) for s in SEEDS}
        cands = {}
        for lv in level.LEVELS:
            lsp = replace(sp, level=lv)
            cands[lv] = self.produce(f"T2-X5-{lv}{self.sfx}", lsp, lambda s, lv=lv: level.apply(cx, sp, s, raw[s], lv),
                                     note=f"поправка уровня {lv} поверх {sid}", base=sid)
        w = self.decide("X5", rule.ORDER["X5"], ser, cands, 1.0)
        return (replace(sp, level=w), cands[w], f"X5-{w}{self.sfx}") if w else (sp, ser, sid)

    def freeze(self, sp: Spec, sid: str) -> None:
        """Спецификация победителей dev на горизонт h (до отчётного прогона; FULL запускает дирижёр)."""
        self.dec["FREEZE"] = {"spec": sp.d(), "last_id": sid, "code_sha": steps.code_sha(), "spec_sha": sp.sha(h=self.h)}
        self.save_dec()
        print(f"h={self.h} FREEZE {sp.d()} last={sid}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--upto", default="END")
    ap.add_argument("--rev", default="", help="ревизия: ступени от X4 под ids с суффиксом .<rev> (№ 213)")
    a = ap.parse_args()
    Chain(a.h, a.rev).run(a.upto)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
