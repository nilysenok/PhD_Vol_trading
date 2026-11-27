"""Цепочка T2 цикла 2: база (итог цикла 1) → F → M (h=22) → T → L → контроли K-v, K-b; один процесс на горизонт.

CLI: python3 -m models_v2.gl3v.t2.c2_chain --h {1,5,22} [--upto F|M|T|L] [--controls]
Регистрация строки (id, h) — до расчёта (note содержит card=<sha8 карточки>); перезапуск продолжает с готовых рядов; правка кода
после регистрации = отказ (нужен новый id). Правило выбора — `rule` цикла 1 без изменений (карточка C2, разд. 4).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2 import c2_steps as S, chain, core, rule, store
from models_v2.gl3v.t2 import ctx as C
from models_v2.gl3v.t2.c2_spec import ORDER, STAGE_F, STAGE_M, STAGE_T, Spec2, base_spec
from models_v2.gl3v.t2.spec import SEEDS

CARD = core.ROOT / "docs/otchety/gl3v/T2/C2_CARD.md"
BASE_ID = {1: "T2-X2a", 5: "T2-X4a.r2", 22: "T2-X2a"}


def cid(name: str) -> str:
    return f"T2-C2-{name}"


class C2:
    def __init__(self, h: int):
        self.h, self.cx, self.keys = h, {}, None
        self.code = S.c2_code_sha()   # контроли (c2_ctrl) подставляют свой sha: их правка не ломает перезапуск стадий
        self.card = hashlib.sha256(CARD.read_bytes()).hexdigest()[:8]
        self.dec_path = store.OUT / f"decisions_c2_h{h}.json"
        self.dec = json.loads(self.dec_path.read_text()) if self.dec_path.exists() else {}
        self.ctx(base_spec(h))

    def ctx(self, sp: Spec2):
        k = (sp.feat, sp.extra, sp.cols8)
        if k not in self.cx:
            self.cx[k] = C.Ctx(self.h, *k)
            if self.keys is None:
                c = self.cx[k]
                self.keys = pd.DataFrame({"date": pd.to_datetime(c.date), "ticker": c.ticker})[np.isin(c.year, core.YEARS)]
        return self.cx[k]

    def load(self, id_: str, seeds=SEEDS) -> dict:
        return {s: store.load(id_, self.h, s, self.keys) for s in seeds}

    def reg(self, id_: str, sp: Spec2, note: str = "", **extra) -> None:
        rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == id_ and r["h"] == str(self.h)]
        if rows:
            if rows[0]["code_sha"] != self.code:
                raise RuntimeError(f"{id_} h={self.h}: код изменён после регистрации — нужен новый id")
            return
        reestr.register(id_, "T2", "2", "dev", self.code,sp.sha(seeds=list(SEEDS), **extra), note=f"card={self.card};{note}", h=self.h)

    def produce(self, id_: str, sp: Spec2, fn, seeds=SEEDS, note: str = "", **extra) -> dict:
        """fn(seed) → ряд или (ряд, info). Регистрация до расчёта; готовый ряд под тем же id обязан быть той же спецификации (Д5)."""
        if store.exists(id_, self.h, seeds):
            old = json.loads(store.meta_path(id_, self.h).read_text()).get("spec")
            if old is not None and old != sp.d():
                raise RuntimeError(f"{id_} h={self.h}: готовый ряд другой спецификации {old} ≠ {sp.d()}")
        self.reg(id_, sp, note, **extra)
        for s in seeds:
            if not store.path(id_, self.h, s).exists():
                t0 = time.time()
                out = fn(s)
                df, info = out if isinstance(out, tuple) else (out, None)
                store.save(id_, self.h, s, df, self.code, sp.d(), time.time() - t0, info)
                print(f"[{time.strftime('%H:%M:%S')}] h={self.h} {id_} seed={s} {time.time() - t0:.0f}s trees={df.groupby('step')['trees'].first().tolist()}", flush=True)
        ser = self.load(id_, seeds)
        d1 = rule.d1_seed(ser)
        if not any(r["kind"] == "res" and r["id"] == id_ and r["h"] == str(self.h) for r in reestr.read()):
            reestr.record(id_, float(np.mean(list(d1.values()))), h=self.h)
        print(f"h={self.h} {id_} D1_dev seeds={ {s: round(v, 5) for s, v in d1.items()} } mean={np.mean(list(d1.values())):.5f}", flush=True)
        return ser

    def cfg(self, name: str, sp: Spec2, note: str = "") -> dict:
        cx = self.ctx(sp)
        return self.produce(cid(name), sp, lambda s: S.run_config2(cx, sp, s), note=note)

    def save_dec(self) -> None:
        self.dec_path.write_text(chain.jdump(self.dec))

    def decide(self, stage: str, names: tuple, prev: dict, cands: dict) -> str | None:
        win, vs_prev, vs_win = rule.choose(names, prev, cands, self.h, 1.0)
        self.dec[stage] = {"winner": win, "vs_prev": vs_prev, "vs_winner": vs_win, "thr": 1.0, "winner_alt_a6": rule.winner_alt(names, vs_prev)}
        self.save_dec()
        for n, r in vs_prev.items():
            print(f"h={self.h} {stage} {n}: gain={r['gain_pct']:.2f}% thr={r['thr']:.2f} A={ {k: int(v) for k, v in r['A'].items()} } pass={r['pass']}", flush=True)
        print(f"h={self.h} {stage} -> {win}", flush=True)
        return win

    def stage(self, key: str, table: dict, sp: Spec2, ser: dict, sid: str, only=None) -> tuple:
        specs = {n: sp.with_(**table[n]) for n in ORDER[key] if only is None or n in only}
        cands = {n: self.cfg(n, s, f"стадия {key}") for n, s in specs.items()}
        w = self.decide(key, ORDER[key], ser, cands)
        return (specs[w], cands[w], cid(w)) if w else (sp, ser, sid)

    def raw_frames(self, sid: str) -> dict:
        return {s: pd.read_parquet(store.path(sid, self.h, s)) for s in SEEDS}

    def level_series(self, ids: dict, sp: Spec2, sid: str, levels: tuple) -> dict:
        """ids {уровень: id}: регистрация всех до расчёта, затем блоки считаются один раз на зерно."""
        cx, raw, cache = self.ctx(sp), self.raw_frames(sid), {}
        for lv, i in ids.items():
            self.reg(i, sp.with_(level=lv), f"уровень {lv} поверх {sid}", base=sid)
        def fn(s, lv):
            if s not in cache:
                cache[s] = S.apply_levels(cx, sp, s, raw[s], levels)
            return cache[s][lv]
        return {lv: self.produce(i, sp.with_(level=lv), lambda s, lv=lv: fn(s, lv), note=f"уровень {lv} поверх {sid}", base=sid) for lv, i in ids.items()}

    def stage_t(self, sp: Spec2, ser: dict, sid: str) -> tuple:
        specs = {"Trel": sp.with_(**STAGE_T["Trel"])}
        cands = {"Trel": self.cfg("Trel", specs["Trel"], "стадия T")}
        if self.h != 1:
            specs["Tavg"] = sp.with_(**STAGE_T["Tavg"])
            tavg = self.cfg("Tavg", specs["Tavg"], "стадия T")
            km = self.level_series({"S4": cid("Km")}, sp, sid, ("S4",))["S4"]
            c = rule.compare(km, tavg, self.h, 1.0)
            ok = bool(c["A"]["A1"] and c["A"]["A3"] and c["A"]["A5"])
            if ok:
                cands["Tavg"] = tavg
            self.dec["T_cond_v"] = {"vs_Km": c, "ok": ok}
            print(f"h={self.h} условие (v) Tavg против Km: gain={c['gain_pct']:.2f}% A1={c['A']['A1']} A3={c['A']['A3']} A5={c['A']['A5']} p={c['p_nw1']:.3f} -> {ok}", flush=True)
        w = self.decide("T", ORDER["T"], ser, cands)
        return (specs[w], cands[w], cid(w)) if w else (sp, ser, sid)

    def stage_l(self, sp: Spec2, ser: dict, sid: str) -> tuple:
        levels = ORDER["L"]
        cands = self.level_series({lv: cid(f"L-{lv}") for lv in levels}, sp, sid, levels)
        w = self.decide("L", levels, ser, cands)
        return (sp.with_(level=w), cands[w], cid(f"L-{w}")) if w else (sp, ser, sid)

    def run(self, upto: str = "L") -> None:
        sp, sid = base_spec(self.h), BASE_ID[self.h]
        ser = self.load(sid)
        print(f"h={self.h} база {sid} D1_dev={np.mean(list(rule.d1_seed(ser).values())):.5f}", flush=True)
        sp, ser, sid = self.stage("F", STAGE_F, sp, ser, sid)
        if upto != "F":
            if self.h == 22:
                sp, ser, sid = self.stage("M", STAGE_M, sp, ser, sid)
            if upto != "M":
                sp, ser, sid = self.stage_t(sp, ser, sid)
                raw_sp, raw_id = sp, sid
                if upto != "T":
                    sp, ser, sid = self.stage_l(sp, ser, sid)
                    self.freeze(sp, sid, raw_sp, raw_id)

    def freeze(self, sp: Spec2, sid: str, raw_sp: Spec2, raw_id: str) -> None:
        self.dec["FREEZE"] = {"spec": sp.d(), "final_id": sid, "raw_id": raw_id, "code_sha": self.code, "spec_sha": sp.sha(h=self.h)}
        self.save_dec()
        print(f"h={self.h} FREEZE {sp.d()} final={sid} raw={raw_id}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--upto", default="L")
    a = ap.parse_args()
    C2(a.h).run(a.upto)   # контроли K-v, K-b — модуль c2_ctrl (после FREEZE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
