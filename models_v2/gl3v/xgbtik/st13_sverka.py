"""Сверка X-017: сводка «T12_17o · T2p» рядом с «без задетых пар IRAO в обучении» (T12_17o_d, T12_17o_d5): `docs/plany/xgb/tik/sverka_irao/SVERKA_IRAO.md` и `.csv`.

  python3 -m models_v2.gl3v.xgbtik.st13_sverka --write | --check

Читает прогнозы full только для пар (ступень, форма), УЖЕ открытых в POPYTKI.csv (иначе — отказ, прогнозы не читаются); числа — `otchet_metrika.evaluate`, цели — `TSELI.csv`, мера —
одностороннее правило (`otchet_odnost`). Счётчики — по json и parquet ячеек (`cells/`). Метка времени в файлы не пишется (сверка `--check`). Выбор картин А и Б файл не меняет.
"""
from __future__ import annotations

import argparse
import json
import sys

from . import otchet_metrika as M, otchet_odnost as O, otchet_popytki as P, st13_excl as E, st13_stages as S, store
from .otchet_tablicy import num, to_csv
from .consts import ANCHORS, DOC, HORIZONS
from .otchet_vybor import HS

OUT = DOC / "sverka_irao"
VARIANTS = ("T12_17o", "T12_17o_d", "T12_17o_d5")
FORMS = ("T2p", "exp")
COEF = ("1", "ln d0", "ln w0", "ln m0", "sn0", "v0")
W = (("full", "full"), ("test2019", "2019"))
TICK = "IRAO"
NOTE = {"T12_17o": "как в круге 5", "T12_17o_d": "без задетых пар IRAO (PARY.csv, 69 пар) в обучении", "T12_17o_d5": "то же со списком PARY_5SKACHKOV.csv (72 пары)"}


def _cell(stage: str, t: str, h: int, y: int, ctx: P.Ctx):
    pq, js = store.paths(stage, t, h, y, ctx.cells)
    return json.loads(js.read_text()), pq.read_bytes()


def metrics(R: dict, T: dict) -> list:
    """[(раздел, ступень, форма, показатель, h, окно, значение)] по шести числам, отклонениям, мере B, dev, IRAO, М16 без IRAO."""
    rows = []
    for (st, f), byh in R.items():
        fact = {(w, h): byh[h]["full" if w == "full" else "t19"] for h in HS for w, _ in W}
        v = O.vklady(fact, T)
        for h in HS:
            m = byh[h]
            rows += [("M17", st, f, "M17", h, "full", m["full"]), ("M17", st, f, "M17", h, "2019", m["t19"]), ("M17", st, f, "M17_dev", h, "dev", m["dev"]),
                     ("otkl", st, f, "otkl_pct", h, "full", 100 * (m["full"] / T[("full", h)] - 1)), ("otkl", st, f, "otkl_pct", h, "2019", 100 * (m["t19"] / T[("test2019", h)] - 1)),
                     ("IRAO", st, f, "QLIKE", h, "full", float(m["tik_full"][TICK])), ("IRAO", st, f, "QLIKE", h, "2019", float(m["tik_t19"][TICK])),
                     ("M16", st, f, "M16_bez_IRAO", h, "full", m["m16_full"]), ("M16", st, f, "M16_bez_IRAO", h, "2019", m["m16_t19"])]
        rows.append(("B", st, f, "B_pct", 0, "6 chisel", 100 * O.mera(v)))
        rows.append(("B", st, f, "chisla_huzhe_5pct", 0, "6 chisel", float(len(O.huzhe(v)))))
    return rows


def counters(ctx: P.Ctx) -> tuple:
    """([(раздел, ступень, показатель, h, окно, значение)], поясняющие строки): исключено пар, пересчитано ячеек, смена общей точки, неизменность 16 бумаг, коэффициенты IRAO."""
    rows, notes = [], {}
    others = [t for t in data_tickers() if t != TICK]
    for v, tune in (("T12_17o_d", "T17o_5d"), ("T12_17o_d5", "T17o_5d5")):
        pairs = E.pairs_of(S.ST13[v]["excl"])
        for h in HS:
            rows.append(("iskl", v, "par_isklucheno", h, "", float(sum(1 for p in pairs if p[2] == h))))
        calc = {st: sum("copied_from" not in _cell(st, t, h, y, ctx)[0] for t in data_tickers() for h in HORIZONS for y in ANCHORS) for st in (tune, v)}
        rows += [("iskl", v, "yacheek_pereschitano_nastrojka", 0, "", float(calc[tune])), ("iskl", v, "yacheek_pereschitano_itog", 0, "", float(calc[v]))]
        chg = [(h, y) for h in HORIZONS for y in ANCHORS if _pn(v, h, y, ctx) != _pn("T12_17o", h, y, ctx)]
        rows.append(("iskl", v, "par_h_yakor_s_novoj_tochkoj_ili_n", 0, "iz 27", float(len(chg))))
        notes[v] = {"chg": chg, "pn": {k: (_pn("T12_17o", *k, ctx), _pn(v, *k, ctx)) for k in chg}}
        same_t = sum(_same(tune, "T17o_5", t, h, y, ctx, True) for t in others for h in HORIZONS for y in ANCHORS)
        same_f = sum(_same(v, "T12_17o", t, h, y, ctx, False) for t in others for h in HORIZONS for y in ANCHORS)
        rows += [("neizm16", v, "nastrojka_krivye_i_yhat_pobitno", 0, "iz 432", float(same_t)), ("neizm16", v, "itog_yhat_pobitno", 0, "iz 432", float(same_f))]
        notes[v]["diff_final"] = [(t, h, y) for t in others for h in HORIZONS for y in ANCHORS if not _same(v, "T12_17o", t, h, y, ctx, False)]
        notes[v]["coef"] = _coefs(v, tune, ctx)
        for (nm, b, a) in notes[v]["coef"]["y19h1"]:
            rows.append(("koef", v, f"IRAO_2019_h1_{nm}_do", 1, "2019", b))
            rows.append(("koef", v, f"IRAO_2019_h1_{nm}_posle", 1, "2019", a))
        rows.append(("koef", v, "max_izmenenie_koef_abs", 0, "27 yacheek", notes[v]["coef"]["max"][0]))
    return rows, notes


def data_tickers() -> tuple:
    from models_v2.gl3v.common import data
    return tuple(data.TICKERS)


def _pn(stage: str, h: int, y: int, ctx: P.Ctx) -> tuple:
    m = _cell(stage, TICK, h, y, ctx)[0]
    return m["point"], m["n_estimators"]


def _same(stage: str, base: str, t: str, h: int, y: int, ctx: P.Ctx, curves: bool) -> bool:
    (ma, pa), (mb, pb) = _cell(stage, t, h, y, ctx), _cell(base, t, h, y, ctx)
    return pa == pb and (not curves or ma["qlike_val"] == mb["qlike_val"])


def _coefs(v: str, tune: str, ctx: P.Ctx) -> dict:
    """Коэффициенты опоры итоговой модели IRAO до и после: якорь 2019, h1 (T12) и наибольшее изменение по 27 ячейкам настройки (T17o_5 → T17o_5d)."""
    b, a = (_cell("T12_17o", TICK, 1, 2019, ctx)[0], _cell(v, TICK, 1, 2019, ctx)[0])
    best = (0.0, None)
    for h in HORIZONS:
        for y in ANCHORS:
            x0, x1 = _cell("T17o_5", TICK, h, y, ctx)[0]["har_final"], _cell(tune, TICK, h, y, ctx)[0]["har_final"]
            for i, n in enumerate(COEF):
                best = max(best, (abs(x1[i] - x0[i]), (h, y, n, x0[i], x1[i])), key=lambda r: r[0])
    return {"y19h1": [(n, b["har_final"][i], a["har_final"][i]) for i, n in enumerate(COEF)], "max": best,
            "n_train": (b["n_train_final"], a["n_train_final"]), "tune": tune}


def render(ctx: P.Ctx, T: dict, R: dict) -> dict:
    met, (cnt, notes) = metrics(R, T), counters(ctx)
    long = [list(r) for r in met] + [[r[0], r[1], "", r[2], r[3], r[4], r[5]] for r in cnt]
    csv_text = to_csv(["razdel", "stupen", "forma", "pokazatel", "h", "okno", "znachenie"], [[*r[:6], num(r[6], 6)] for r in long])
    return {"SVERKA_IRAO.csv": csv_text, "SVERKA_IRAO.md": _md(met, cnt, notes, T)}


def _md(met: list, cnt: list, notes: dict, T: dict) -> str:
    from .st13_sverka_md import report
    return report(met, cnt, notes, T, VARIANTS, FORMS, NOTE, COEF)


def build(ctx: P.Ctx, log=print) -> dict:
    opened = {(r["stupen"], r["forma"]) for r in P.read_table(ctx.popytki)}
    miss = [(s, f) for s in VARIANTS for f in FORMS if (s, f) not in opened]
    if miss:
        raise SystemExit(f"ОТКАЗ: пары {miss} не открыты в {ctx.popytki.name}; прогнозы не читались")
    from . import st13_otchet
    st13_otchet.st13_register_all()
    T = M.load_targets(ctx.tseli)
    R = M.evaluate(list(VARIANTS), ctx.cells, log, {s: list(FORMS) for s in VARIANTS})
    return render(ctx, T, R)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    files = build(P.Ctx(), log=lambda *_: None)
    if a.write:
        OUT.mkdir(parents=True, exist_ok=True)
        for n, t in files.items():
            (OUT / n).write_text(t, encoding="utf-8")
        print(f"записано {len(files)} файлов в {OUT}")
        return 0
    bad = [n for n, t in files.items() if not (OUT / n).exists() or (OUT / n).read_text(encoding="utf-8") != t]
    print("расхождение: " + ", ".join(bad) if bad else f"сверка: {len(files)} файлов совпали")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
