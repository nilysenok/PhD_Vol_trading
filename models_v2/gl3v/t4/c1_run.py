"""Цикл 1 гибрида (T4-D1, dev). CLI (из корня репозитория, 1 поток):

  python3 -W ignore -m models_v2.gl3v.t4.c1_run <команда>
  gate      ворота П-1 (Σr² M10 = RV шкалы О) по бумаге и году -> C1_GATE_P1.csv, ветка (pass / fail)
  channels  каналы цикла 1: D1 dev, сверка с заморозкой, sha рядов -> C1_CHANNELS.csv
  m10       склад состояний M10 (бары < 2022-01-01) -> data/regen/gl3v/T4/C1_m10_tables.parquet
  register  регистрация всех пар (id, h) в реестре ДО расчёта; check-reg — проверка порядка и полноты
  pit       «будущее не меняет прошлое»: ступени на реальном кадре, цели и состояния будущего заменены случайными
  smoke     прогон h = 1 без записи (только исключения и время)
  run       лестница, V1c, C1, C2, абляции по h и шкалам -> `C1_unit_h<h>_<scale>.pkl`, ряды parquet, результаты в реестр
  scope     максимальные даты панели, t⁺, баров M10 (должны быть < 2022-01-01)
Команды с суффиксом `-r2` (`m10-r2`, `register-r2`, `check-reg-r2`, `pit-r2`, `smoke-r2`, `run-r2 [h]`) — ревизия шкалы С без сессий
выходного дня (Р2-T4F2): только шкала С, id `T4.<ступень>.C.r2`, склад `C1_m10_tables.r2.parquet`, `C1_unit_h<h>_C.r2.pkl`.
Отчёт — `c1_rep` (прежний цикл) и `c1_r2` (ревизия).
"""
from __future__ import annotations

import json
import pickle
import sys
import time

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, evalq, reestr
from models_v2.gl3v.t4 import c1_data as D, c1_final as FIN, c1_ladder as LD, c1_m10 as M, c1_out as O, c1_stage as S

SMOKE = False


def branch() -> str:
    g = pd.read_csv(O.DOC / "C1_GATE_P1.csv")
    return "pass" if (g["share_bad_all"] <= 0.01).all() else "fail"


def gate() -> None:
    pan = data.load("dev")
    rv = {t: g.set_index("date")["rv"] for t, g in pan.groupby("ticker")}
    df = pd.DataFrame([r for t in data.TICKERS for r in M.gate_rows(t, rv[t])])
    O.write_new(df, O.DOC / "C1_GATE_P1.csv")
    bad = df[df["share_bad_all"] > 0.01]
    print(f"ворота П-1: бумаго-лет {len(df)}, нарушают (> 1 % дат) {len(bad)}; ветка {branch()}")
    print(bad.groupby("ticker")["share_bad_all"].agg(["count", "max"]).to_string())


def channels() -> None:
    rows, shas = [], []
    for h in D.H:
        fr = D.frame(h)
        geo, sm = D.channel_rows(fr), D.seed_means(fr, h)
        for k in "HXL":
            frozen = D.D1_FROZEN[k][h]
            mean = geo["H"] if k == "H" else sm[k]["mean"]
            rows.append(dict(h=h, channel=k, d1_geo_mean=geo[k], d1_seed42=geo.get(k + "42", geo[k]), d1_seed_mean=mean, d1_frozen=frozen,
                             ok=bool(round(mean, 4) == frozen)))
        for k, ps in D.paths(h).items():
            shas += [dict(h=h, channel=k, file=str(p.relative_to(D.ROOT)), sha256=D.sha_file(p)) for p in ps]
    df = pd.DataFrame(rows)
    O.write_new(df, O.DOC / "C1_CHANNELS.csv")
    O.write_new(pd.DataFrame(shas), O.DOC / "C1_CHANNEL_SHA.csv")
    print(df.round(4).to_string())


def m10():
    df = M.build()
    meta = json.loads(M.OUT.with_suffix(".json").read_text())
    print("m10", len(df), meta)
    return df


def _unit(h: int, scale: str, br: str, m10df) -> dict:
    full = br == "pass" or scale == "C"
    fr = LD.make_frame(h, scale, m10df if full else None)
    steps = S.steps_of(fr)
    ch = LD.make_channels(fr, steps, scale)
    top = S.top_tercile(fr, M.rvc_map(m10df)) if full else None
    slots = ("P", "X", "L", "W", "U", "D", "G") if full else ("P", "L")
    out = LD.ladder(fr, steps, ch, h, scale, top, slots)
    b0, chain = out["b0"], out["chain"]
    f_lf = out["final"]["geo"]
    d1_f = D.d1_of(fr, f_lf)
    v1_lf, v1_log = FIN.v1c(fr, ch["geo"])
    src, col = (m10df, "rvc") if scale == "C" else (data.load("dev"), "rv")  # история RV бумаги в шкале цели
    hist = {t: g.set_index("date")[col] for t, g in src.groupby("ticker")}
    c1_lf = FIN.c1_control(fr, steps, hist)
    state_chain = [c for c in chain if c in ("X1", "W1", "W1s", "U1", "D1", "D1r", "G1")]
    c2 = FIN.c2_control(fr, steps, ch["geo"], b0, chain, top, d1_f) if state_chain else None
    abl_ids = [] if SMOKE or not chain else O.register_abl(chain, h, scale, br)  # регистрация до расчёта абляций
    abl = FIN.ablations(fr, steps, ch["geo"], b0, chain, top, d1_f) if chain else []
    series = {"H": ch["geo"]["H"], "X": ch["geo"]["X"], "L": ch["geo"]["L"], "B0": ch["geo"][b0], "F": f_lf, "V1c": v1_lf, "C1": c1_lf, **out["res"]["geo"]}
    d1 = {k: D.d1_of(fr, v) for k, v in series.items()}
    d1["V1c_F2"] = float(evalq.d1(evalq.align({"s": D.series(fr, v1_lf)}), ["s"], D.DEV_YEARS[1:])["s"])
    return dict(h=h, scale=scale, branch=br, b0=b0, chain=chain, rows=out["rows"], logs=out["logs"], series=series, d1=d1, v1_log=v1_log,
                c2=c2, abl=abl, abl_ids=abl_ids, d1_channels=out["d1_ch"], key=fr[["date", "ticker", "y", "tp"]].copy(), ch42={k: v for k, v in ch["s42"].items()},
                n_rows=len(fr))


def run(only_h=None) -> None:
    br = branch()
    if not SMOKE:  # отказ ДО расчёта и записи: незарегистрированная единица не считается (№ 216)
        miss = O.unregistered([(O.sid(nm, sc, br), h) for sc, stages in O.scales(br) for h in (only_h or D.H) for nm in stages])
        if miss:
            raise RuntimeError(f"не зарегистрировано до расчёта (c1_run register): {miss[:5]}{' …' if len(miss) > 5 else ''}")
    m10df = m10()
    for sc, stages in O.scales(br):
        for h in (only_h or D.H):
            path = O.DATA / f"C1_unit_h{h}_{sc}{O.REV}.pkl"
            if path.exists() and not SMOKE:
                print("пропуск (есть)", path.name)
                continue
            t0 = time.time()
            u = _unit(h, sc, br, m10df)
            if SMOKE:
                print(f"smoke h={h} {sc}: {time.time() - t0:.0f} с, строк {u['n_rows']}, без вывода результатов", flush=True)
                continue
            fr = pd.DataFrame(u["key"]).rename(columns={"y": "rv"})
            for nm, lf in u["series"].items():
                if nm in ("H", "X", "L") and sc == "O":
                    continue
                o = fr[["date", "ticker", "rv"]].assign(f=np.exp(lf))
                O.write_new(o, O.DATA / f"{O.sid(nm, sc, br)}.h{h}.parquet")
            O.DATA.mkdir(parents=True, exist_ok=True)
            with open(path, "xb") as f:
                pickle.dump(u, f)
            for nm in stages:
                if nm == "C2":
                    if u["c2"] is not None:
                        reestr.record(O.sid(nm, sc, br), float(np.mean(u["c2"]["d1_perm"])), h=h)
                    continue
                reestr.record(O.sid(nm, sc, br), float(u["d1"][nm]), h=h)
            for (nm, i), a in zip(u["abl_ids"], u["abl"]):
                reestr.record(i, float(a["d1"]), h=h)
            print(f"unit h={h} {sc}: {time.time() - t0:.0f} с, B0 {u['b0']}, цепочка {u['chain']}", flush=True)


def pit() -> None:
    """Для ступеней на реальном кадре шкалы С h = 5: подмена целей пар (t⁺ ≥ начала месяца m) и состояний/прогнозов строк после месяца m
    случайными числами не меняет прогнозов месяцев ≤ m."""
    from models_v2.gl3v.t4 import c1_pit
    c1_pit.run(m10())


def scope() -> None:
    m = m10()
    pan = data.load("dev")
    bmax = max(pd.read_parquet(M.BARS / f"{t}.parquet", filters=[("begin", "<", M.CUT)], columns=["begin"])["begin"].max() for t in data.TICKERS)
    fr = {h: D.scope_report(D.frame(h)) for h in D.H}
    print("панель max date", pan["date"].max().date(), "| кадры", fr, "| M10 таблица max date", m["date"].max().date(), "| бары max begin", bmax)
    assert pan["date"].max() <= pd.Timestamp("2021-12-31") and bmax < M.CUT and m["date"].max() < M.CUT


def main(argv: list) -> None:
    global SMOKE
    cmd = argv[0]
    if cmd.endswith("-r2"):  # ревизия r2 (Р2-T4F2): шкала С без сессий выходного дня; ids `…C.r2`, склад M10 `…r2.parquet`
        O.use_r2()
        cmd = cmd[:-3]
    if cmd == "gate":
        gate()
    elif cmd == "channels":
        channels()
    elif cmd == "m10":
        m10()
    elif cmd == "register":
        print("зарегистрировано пар:", O.register_all(branch()))
    elif cmd == "check-reg":
        p = O.check_reg(branch())
        print("\n".join(p) or "реестр: ок")
        sys.exit(1 if p else 0)
    elif cmd == "pit":
        pit()
    elif cmd == "smoke":
        SMOKE = True
        run(only_h=[1])
    elif cmd == "run":
        run(only_h=[int(argv[1])] if len(argv) > 1 else None)  # один горизонт — для параллельного счёта h = 1, 5, 22
    elif cmd == "scope":
        scope()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
