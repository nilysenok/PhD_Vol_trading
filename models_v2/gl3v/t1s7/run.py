"""T1S7: запуск (карточка `T1/S7/S7_CARD.md`). python3 -W ignore -m models_v2.gl3v.t1s7.run --reg | --dev | --full | --status
--reg: регистрация пар dev (кандидаты и контроль) ДО счёта; снимок охраняемых основ `guard.json` (один раз); --dev: счёт и решение (42) против точной и против рекомендованной,
сочетание принятых (регистрация перед его счётом, только h = 5), рекомендация (43); --full: full принятых (регистрация до расчёта); --status: только чтение — регистрация и основы.
Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import hashlib
import json
import sys
import warnings

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import render
from models_v2.gl3v.t1s4 import s4_tables as T4

from . import calc as C, spec as S, tables as TB

warnings.filterwarnings("ignore", message=".*matmul.*")
FLAGS = ("--reg", "--dev", "--full", "--status")
DEC, INP, GUARD = S.DOCS / "decision.json", S.DOCS / "inputs.json", S.DOCS / "guard.json"
REG_PATH = reestr.REESTR  # тесты подменяют путь (изоляция боевого реестра)
GUARDED = ("docs/otchety/gl3v/FIX/FIX_h1.json", "docs/otchety/gl3v/FIX/FIX_h5.json", "data/regen/gl3v/T1/T1s5.Z.K1E1.KL0.dev.h1.parquet", "data/regen/gl3v/T1/T1s5.Z.K1E1.KL0.full.h1.parquet",
           "data/regen/gl3v/T1/T1c10.E1.KL1.dev.h5.parquet", "data/regen/gl3v/T1/T1c10.E1.KL1.full.h5.parquet", "models_v2/gl3v/t1s5/calc.py", "models_v2/gl3v/t1s5/spec.py",
           "models_v2/gl3v/t1c10/c10_eng.py", "models_v2/gl3v/t1c10/c10_spec.py")  # только то, что определяет числа основ (соседние листы правят отчёты C10 — они не охраняются)


def plan() -> list:
    """Пары dev, регистрируемые до первого счёта: (h, имя, роль). Сочетание h = 5 регистрируется отдельно, перед своим счётом."""
    return [(h, n, "select") for h in S.HS for n in S.SINGLES[h]] + [(h, S.CONTROL, "control") for h in S.HS]


def plan_ids() -> list:
    return [(i, h) for h, n, _ in plan() for i in S.ids_of(h, n, S.build(h, n))]


def register(ids: list, h: int, scope: str, role: str) -> None:
    for i in ids:
        try:
            reestr.register(i, "T1", S.CYCLE, scope, S.code_sha(), S.card_sha(), note=f"role={role};card={S.card_sha()[:8]}", path=REG_PATH, h=h)
        except reestr.RegistryError as e:
            if "уже зарегистрирована" not in str(e):
                raise


def registered_ok(pairs: list, scope: str) -> tuple:
    """(число пар, зарегистрированных в scope с текущими кодом и карточкой; всего пар); только чтение."""
    have = {(r["id"], r["h"]): r for r in reestr.read(REG_PATH) if r["kind"] == "reg" and r["scope"] == scope}
    ok = sum(1 for i, h in pairs if (r := have.get((i, str(h)))) is not None and r["code_sha"] == S.code_sha() and r["params_sha"] == S.card_sha())
    return ok, len(pairs)


def need_registered(pairs: list, scope: str) -> None:
    """Все пары [(id, h)] зарегистрированы в scope с текущими кодом и карточкой, иначе отказ ДО расчёта."""
    have = {(r["id"], r["h"]): r for r in reestr.read(REG_PATH) if r["kind"] == "reg" and r["scope"] == scope}
    for i, h in pairs:
        r = have.get((i, str(h)))
        if r is None or r["code_sha"] != S.code_sha() or r["params_sha"] != S.card_sha():
            raise SystemExit(f"{i} (h={h}): не зарегистрирована или код/карточка изменены после регистрации")


def record(res: dict, h: int) -> None:
    done = {(r["id"], r["h"]) for r in reestr.read(REG_PATH) if r["kind"] == "res"}
    for i, x in res.items():
        if (i, str(h)) not in done:
            reestr.record(i, float(x), path=REG_PATH, h=h)


def save(df: pd.DataFrame, h: int, name: str, kl: str, window: str) -> None:
    S.OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(S.series_path(h, name, kl, window), index=False)


def js(o):
    """Скаляры numpy — в обычные числа (иначе `default=str` превратил бы их в строки)."""
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(f"{type(o).__name__} не сериализуется")


def sha_file(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def guard_snapshot() -> dict:
    """sha охраняемых основ: ряды рекомендованных, манифесты FIX и модули, определяющие числа основ (t1s5, t1c10)."""
    return {g: sha_file(S.ROOT / g) for g in GUARDED}


def run_candidate(h: int, name: str, role: str) -> tuple:
    """Один кандидат: пары уже зарегистрированы; ряд; КЛ по (24) на своём ряде (37); решение (42) против обеих баз. Возвращает (строка, строки КЛ, годы, бумаги)."""
    sp = S.build(h, name)
    ids = S.ids_of(h, name, sp)
    need_registered([(i, h) for i in ids], "dev")
    base = C.series_of(sp, "dev")
    pick, rows, sel = C.pick_kl(base, h, sp.kls)
    step = TB.step_row(h, name, role, sp, pick, sel)
    save(base, h, name, "KL0", "dev")
    if pick != "KL0":
        save(sel, h, name, pick, "dev")
    res = {ids[0]: rows[0]["M17_KL0"] if rows else step["m17_simple"]} | {S.pair_id(h, name, r["variant"]): r["M17"] for r in rows}
    record(res, h)
    yrs, tks = TB.years_ticks(sel, h)
    vrows = [{"h": h, "cand": name} | {k: v for k, v in r.items() if k != "window"} for r in rows]
    return step, vrows, [a | {"h": h, "cand": name} for a in yrs], [a | {"h": h, "cand": name} for a in tks]


def best(cands: list) -> dict | None:
    """Простейшая из принятых по (43): параметры → гиперпараметры → М17 dev."""
    return min(cands, key=lambda s: (s["params"], s["hyper"], s["m17_simple"])) if cands else None


def combo(steps: list, h: int) -> str | None:
    """Имя сочетания h = 5: простейший принятый блок RV + простейшие принятые групповые члены (оба измерения), иначе None."""
    acc = [s for s in steps if s["accepted"]]
    b, g = best([s for s in acc if s["cand"] in S.BLOCKS]), best([s for s in acc if s["cand"] in S.GROUPS])
    return S.combo_name((b["cand"], g["cand"])) if h == 5 and b and g else None


def recommend(h: int, base_row: dict, steps: list) -> dict:
    """Простейшая из принятых и действующей рекомендованной (43): параметры → компоненты → гиперпараметры → М17 dev."""
    cands = [base_row] + [s for s in steps if s["accepted"]]
    rec = min(cands, key=lambda s: (s["params"], s["components"], s["hyper"], s["m17_simple"]))
    return rec | {"exhausted": rec is base_row}


def base_row(h: int) -> tuple:
    """Основа (действующая рекомендованная): строка из её ряда против обеих баз (для таблиц «до / после»); ряд не пересчитывается."""
    sp = S.base_spec(h)
    kl = "KL0" if h == 1 else "KL1"
    sel = TB.rec_frames(h, "dev")[0]
    yrs, tks = TB.years_ticks(sel, h)
    return TB.step_row(h, "BASE", "base", sp, kl, sel) | {"id": S.BASE_ID[h]}, [a | {"h": h, "cand": "BASE"} for a in yrs], [a | {"h": h, "cand": "BASE"} for a in tks]


def run_h(h: int) -> dict:
    steps, vrows, years, ticks = [], [], [], []
    brow, by, bt = base_row(h)
    years, ticks = years + by, ticks + bt
    for n in S.SINGLES[h]:
        st, v, y, t = run_candidate(h, n, "select")
        steps.append(st)
        vrows, years, ticks = vrows + v, years + y, ticks + t
        print(f"h{h} {n}: {st['loss_pct']:.2f}/{st['upper90_pct']:.2f} (точная) {st['r_loss_pct']:.2f}/{st['r_upper90_pct']:.2f} (рек.) {'принята' if st['accepted'] else 'нет'}")
    cn = combo(steps, h)
    if cn:
        register(S.ids_of(h, cn, S.build(h, cn)), h, "dev", "select")  # регистрация перед счётом сочетания
        st, v, y, t = run_candidate(h, cn, "select")
        steps.append(st)
        vrows, years, ticks = vrows + v, years + y, ticks + t
        print(f"h{h} {cn}: {st['loss_pct']:.2f}/{st['upper90_pct']:.2f} (точная) {st['r_loss_pct']:.2f}/{st['r_upper90_pct']:.2f} (рек.) {'принята' if st['accepted'] else 'нет'}")
    st, v, y, t = run_candidate(h, S.CONTROL, "control")
    ctrl = [st]
    vrows, years, ticks = vrows + v, years + y, ticks + t
    return {"base": brow, "steps": steps, "controls": ctrl, "recommended": recommend(h, brow, steps), "vrows": vrows, "years": years, "ticks": ticks}


def inputs() -> dict:
    """Снимок закрытых чисел: точная, рекомендованные на dev и full (из рядов), цели, sha охраняемых основ (класс № 178: отчёты читают только эти файлы)."""
    return {"exact": {str(h): T4.exact_numbers(h) | {"goal": S.GOALS[h]} for h in S.HS}, "base_full": {str(h): TB.base_full_row(h) for h in S.HS},
            "guard": guard_snapshot(), "card_sha": S.card_sha(), "code_sha": S.code_sha()}


def run_dev() -> int:
    need_registered(plan_ids(), "dev")
    C.panel("dev")
    dec = {"code_sha": S.code_sha(), "card_sha": S.card_sha(), "B": 2000, "seed": 2811}
    allv, ally, allt = [], [], []
    for h in S.HS:
        r = run_h(h)
        allv, ally, allt = allv + r.pop("vrows"), ally + r.pop("years"), allt + r.pop("ticks")
        dec[f"h{h}"] = r
        print(f"h{h}: рекомендована", r["recommended"]["id"], "(основа сохранена)" if r["recommended"]["exhausted"] else "")
    S.DOCS.mkdir(parents=True, exist_ok=True)
    for n, x in (("s7_dev_variants.csv", allv), ("s7_dev_years.csv", ally), ("s7_dev_ticks.csv", allt)):
        (S.DOCS / n).write_text(render.csv_text(pd.DataFrame(x)), encoding="utf-8")
    DEC.write_text(json.dumps(dec, indent=1, ensure_ascii=False, default=js), encoding="utf-8")
    INP.write_text(json.dumps(inputs(), indent=1, ensure_ascii=False, default=js), encoding="utf-8")
    return 0


def run_full() -> int:
    if not DEC.exists():
        print("full не считается: нет decision.json (dev не считался)")
        return 2
    dec = json.loads(DEC.read_text(encoding="utf-8"))
    acc = [(h, x) for h in S.HS for x in dec[f"h{h}"]["steps"] if x["accepted"]]
    if len(acc) > S.FULL_MAX:  # карточка, разд. 5: пар full не больше четырёх; отказ до любой регистрации и записи
        print(f"full не считается: принятых {len(acc)} > {S.FULL_MAX} (потолок N карточки); нужно решение дирижёра")
        return 2
    rows, years, ticks = [], [], []
    for h in S.HS:
        for s in (x for x in dec[f"h{h}"]["steps"] if x["accepted"]):
            name, kl = s["cand"], s["selected_kl"]
            sp = S.build(h, name)
            fid = [S.full_id(h, name)]
            register(fid, h, "full", "full")
            need_registered([(fid[0], h)], "full")
            base = C.series_of(sp, "full")
            sel = base if sp.sig else C.calibrate(base, h, kl)
            save(sel, h, name, kl, "full")
            r, y, t = TB.full_row(h, name, kl, sel)
            record({fid[0]: r["m17_full"]}, h)
            rows.append(r | {"kl": kl})
            years += [a | {"cand": name} for a in y]
            ticks += [a | {"cand": name} for a in t]
            print(f"full h{h} {name} {kl}: М17 {r['m17_full']:.4f} (цель {r['goal']})")
    cols = {"s7_full_rows.csv": (rows, ["h", "cand", "kl"]), "s7_full_years.csv": (years, ["h", "cand", "year"]), "s7_full_ticks.csv": (ticks, ["h", "cand", "ticker"])}
    for n, (x, c) in cols.items():
        (S.DOCS / n).write_text(render.csv_text(pd.DataFrame(x, columns=None if x else c)), encoding="utf-8")
    if not rows:
        print("принятых на dev нет: full не считался")
    return 0


def run_reg() -> int:
    if not S.CARD.exists():
        print("нет карточки S7_CARD.md: регистрация до карточки не делается")
        return 2
    if not GUARD.exists():
        GUARD.write_text(json.dumps(guard_snapshot(), indent=1, ensure_ascii=False), encoding="utf-8")  # один раз; перезаписи нет
    for h, n, role in plan():
        register(S.ids_of(h, n, S.build(h, n)), h, "dev", role)
    ok, n = registered_ok(plan_ids(), "dev")
    print(f"зарегистрировано {ok} из {n}")
    return 0 if ok == n else 1


def run_status() -> int:
    """Только чтение: регистрация (код и карточка текущие) и охраняемые основы против снимка `guard.json`."""
    ok, n = registered_ok(plan_ids(), "dev")
    print(f"зарегистрировано {ok} из {n}")
    snap = json.loads(GUARD.read_text(encoding="utf-8")) if GUARD.exists() else None
    same = snap is not None and snap == guard_snapshot()
    print("основы не изменены" if same else "ОСНОВЫ ИЗМЕНЕНЫ или нет снимка guard.json")
    return 0 if ok == n and same else 1


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in FLAGS:
        print("флаги:", *FLAGS)
        return 2
    return {"--reg": run_reg, "--dev": run_dev, "--full": run_full, "--status": run_status}[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
