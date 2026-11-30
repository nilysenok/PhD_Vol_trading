"""T3C10: отчёты C10_DEV.md и C10_FULL.md из рядов и решений (генератор; числа — только из рядов, мет и `C10_DECISIONS.json`).

python3 -W ignore -m models_v2.gl3v.t3c10.report --write|--check dev|full    (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
N — по строкам `T3c10.*`, относящимся к решённым ступеням (класс № 178/215): повторная регистрация других ступеней или `.full` отчёт закрытого этапа не меняет.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s4.report import f, tab
from models_v2.gl3v.t3c10 import cal, chain, spec as S

PATH = {"dev": S.DOC / "C10_DEV.md", "full": S.DOC / "C10_FULL.md"}
F2F_FILE = S.OUT / "T3c5.F2f.full.h1.s0.parquet"
YEARS = list(range(2017, 2022))


def decided() -> list:
    return chain.load()


def own_ids() -> list:
    ids = [f"{S.PREFIX}.CARD"]
    for d in decided():
        ids += [S.label(d["id"])] + [f"{S.label(d['id'])}.{v}" for v in S.CALS]
    return ids


def inputs_sha() -> str:
    files = [S.CARD, S.DECISIONS] + [p for d in decided() for p in S.files(d["id"], "dev", tuple(d["cfg"]["seeds"])) + S.es_files(d["id"], "dev", tuple(d["cfg"]["seeds"]))] + chain.BASE_FILES
    return reg.sha_files(files)[:16]


def counts() -> tuple:
    have = {r["id"] for r in reestr.read() if r["kind"] == "reg" and r["h"] == str(S.H)}
    miss = [i for i in own_ids() if i not in have]
    assert not miss, f"в реестре нет строк {miss}"
    return len(own_ids())


def r2_flags(m: dict) -> list:
    return [("(а) эффект D1 ≥ 1,0 %", f"{m['gain_pct']:+.3f} %", m["gain_pct"] >= 1.0), ("(б) лет лучше базы из 5 ≥ 3", f"{m['years_better']}", m["years_better"] >= 3),
            ("(б) худший год ≥ −5,0 % (граница включена)", f"{m['worst_year_pct']:+.2f} %", m["worst_year_pct"] >= -5.0), ("(в) бумаг лучше из 17 ≥ 10", f"{m['tickers_better']}", m["tickers_better"] >= 10),
            ("(г) DM (Ньюи–Уэст) односторонний p < 0,10", f"{m['dm_nw_p1']:.4f}", m["dm_nw_p1"] < 0.10), ("(д) лучше на каждом из 3 зёрен", "да" if m["seeds_all_better"] else "нет", bool(m["seeds_all_better"]))]


def verdict(d: dict) -> str:
    if d["accepted"]:
        return "принята"
    if d["id"] == "TR":
        return "не принята R2: " + ", ".join(t for t, _, ok in r2_flags(d["r2"]) if not ok)
    n = d["ni"]
    return "не принята (42): " + ", ".join(t for t, ok in (("(а) потеря > 0,5 %", n["cond_a"]), ("(б) верхняя граница > 1,0 %", n["cond_b"])) if not ok)


def state_of(r: dict) -> str:
    """Состояние нерешённой ступени: после первой не принятой S-ступени все следующие — «после остановки (50)» (счёт не начат)."""
    stopped = any(d["id"] != "TR" and not d["accepted"] for d in decided())
    return "после остановки (50)" if stopped and r["status"] not in ("принята", "не принята", "к счёту") else r["status"]


def stage_rows() -> list:
    dec = {d["id"]: d for d in decided()}
    out = []
    for r in chain.status():
        k = r["id"]
        if k not in dec:
            out.append([S.label(k), S.TEXT[k], "—", "—", "—", "—", state_of(r)])
            continue
        d = dec[k]
        crit = f"R2: эффект D1 {d['r2']['gain_pct']:+.3f} %, лет лучше {d['r2']['years_better']}, худший {d['r2']['worst_year_pct']:+.2f} %" if k == "TR" else \
            f"потеря {d['ni']['loss_pct']:+.3f} %, верхняя 90 % {d['ni']['upper90_pct']:+.3f} %"
        steady = "—" if k == "TR" else f"{d['steady']['years_not_worse']} / {d['steady']['tickers_not_worse']}"
        out.append([S.label(k), S.TEXT[k], d["pick"], f(d["dev"]["M17"]), crit, steady, verdict(d)])
    return out


def cal_table(d: dict) -> list:
    return tab(["КЛ", "М17 dev", "снижение против КЛ0, %", "лет лучше из 5", "DM p1", "принята (24)", "выбрана"],
               [[c["variant"], f(c["M17"]), f"{c['rel_pct']:+.3f}", c["years_better"], f"{c['dm_p1']:.4f}", "да" if c["accepted"] else "нет", "да" if c["selected"] else ""] for c in d["cal_rows"]])


def base_info() -> dict:
    raw = chain.base_raw()
    m = sel.m17_pair(raw, [d[cal.KEYS] for d in raw], S.H, "dev")
    steps = json.loads((S.OUT / f"{S.BASE_ID}.h{S.H}.s42.json").read_text())["steps"]
    return {"M17": m["M17"], "trees_2021": [s for s in steps if s["year"] == 2021][0]["n_trees"]}


def cx_rows() -> list:
    b = base_info()
    out = [[S.BASE_ID + " (K1p)", 234, "—", b["trees_2021"], "—", 3, "—", "справка: сведений о листьях в ряду нет"]]
    for d in decided():
        c = chain.complexity(d["id"])
        out.append([S.label(d["id"]), c["features"], c["leaves_2021"], c["trees_2021"], f"{c['leaves_mean']:.0f} / {c['trees_mean']:.0f}", c["seeds"], f"{c['fit_sec']:.2f}", f"{c['n_fit_2021']}"])
    return out


def dev_text() -> list:
    dec = {d["id"]: d for d in decided()}
    b = base_info()
    out = ["# C10_DEV — LightGBM h1: «год Y−1 в обучении» с калибровкой по (24) (TR) и упрощение (S1–S3), dev 2017–2021", "",
           f"Статус: разработка 2018–2021 (строгое окно t⁺ ≤ 31.12.2021), исследовательский результат (потолок). Карточка `T3/C10/CARD.md`, регистрация до счёта; строк реестра `T3c10.*` (reg, по решённым ступеням и карточке): {counts()}. "
           f"Код ступеней (spec, fit, cal, chain) sha `{reg.sha_files(S.code_files())[:16]}`; снимок входов (карточка, решения, ряды, ES-прогнозы, база `{S.BASE_ID}`) `{inputs_sha()}`. LightGBM `n_jobs = 1`; "
           "потери трёх зёрен усредняются (61). База TR — `T3c2.RG4` (K1p в ряду; на dev равна итогу F2f), три парных зерна.", ""]
    out += [f"База: `{S.BASE_ID}` + K1p, М17 dev {f(b['M17'])}.", ""]
    out += tab(["ступень", "что меняется", "КЛ (выбор на своём ряде)", "М17 dev", "критерий", "лет / бумаг не хуже точной (87)", "решение"], stage_rows()) + [""]
    if "TR" in dec:
        d = dec["TR"]
        out += ["Правило R2 для TR против `T3c2.RG4` (K1p), цель — снижение D1 dev:", ""] + tab(["условие", "значение", "выполнено"], [[t, v, "да" if ok else "нет"] for t, v, ok in r2_flags(d["r2"])]) + [""]
        r = d["r2"]
        out += [f"D1 dev: база {r['D1_base']:.4f}, TR {r['D1_cand']:.4f}; эффект по годам 2017–2021, %: " + ", ".join(f"{y} {g:+.2f}" for y, g in zip(YEARS, r["year_gain_pct"])) + f". М17 dev TR с КЛ {d['pick']}: {f(d['dev']['M17'])} "
                f"({100 * (d['dev']['M17'] / b['M17'] - 1):+.2f} % к базе). Порог (а) не двигается; «почти прошла» не принимается.", ""]
    for k in S.ORDER:
        if k in dec:
            out += [f"Калибровки на собственном ряде `{S.label(k)}` (правило (24); K1p — поправка базы, простейшая в порядке выбора):", ""] + cal_table(dec[k]) + [""]
    out += ["Сложность (43) обученных ступеней (шаг 2021, зерно 42; среднее по шагам — листья / деревья; время обучения — медиана по моделям, с):", ""]
    out += tab(["версия", "входы", "листьев (шаг 2021)", "деревьев (шаг 2021)", "ср. листьев / деревьев", "зёрна", "время обучения, с", "строк обучения шага 2021"], cx_rows()) + [""]
    out += ["Не посчитано и почему: " + ("; ".join(f"`{S.label(r['id'])}` — {state_of(r)}" for r in chain.status() if r["status"] not in ("принята", "не принята")) or "всё решено") + ". Контроли к1 и к2 — только при принятой TR (карточка, разд. 6); full — только у принятых (70).", "",
            "↺ Выбор КЛ у TR: K1p хуже лучшей принятой КЛ на более чем 0,5 % по М17 dev, поэтому правило (24) выбирает более простую из уложившихся в допуск; решения не пересматривались.", "",
            "↺ S1 использует постоянный набор HP = медиана выборов S4a 2018–2021; для шагов 2017–2021 он содержит выборы более поздних шагов (мягкий взгляд вперёд внутри dev; карточка, разд. 5). Решение читать с этой оговоркой.", "",
            "↺ До регистрации измерялось только техническое: время ES-фазы шага 2021 и побитное совпадение её прогноза с `T3c2.RG4` (карточка, разд. 1); вложение проверено командой `run control` (три зерна × пять шагов, побитно, ряды с K1p и ES-прогнозы).", ""]
    return out


def geo_frames(frames: list) -> "object":
    """Геометрическое среднее прогнозов зёрен (как у F2f): exp(mean ln f) по общим строкам (date, ticker)."""
    m = frames[0][["date", "ticker", "rv"]].copy()
    for i, fr in enumerate(frames):
        m = m.merge(fr[["date", "ticker", "f"]].rename(columns={"f": f"f{i}"}), on=["date", "ticker"], validate="one_to_one")
    m["f"] = np.exp(np.mean([np.log(m[f"f{i}"].to_numpy(float)) for i in range(len(frames))], axis=0))
    return m[["date", "ticker", "rv", "f"]]


def f2f_full() -> float:
    raw = sel.raw_frames([[F2F_FILE]], S.H)
    return sel.m17_pair(raw, [d[cal.KEYS] for d in raw], S.H, "full")["M17"]


def full_text() -> list:
    dec = {d["id"]: d for d in decided()}
    acc = [k for k, d in dec.items() if d["accepted"]]
    g, base = S.GOAL, f2f_full()
    out = ["# C10_FULL — LightGBM h1, цикл C10, full 2017–2025", "",
           f"Статус: исследовательский результат (потолок); М17 full считается только у принятых по dev ступеней (70). Цель {g:.3f}. Снимок входов `{inputs_sha()}`. Итог F2f (`{F2F_FILE.name}`): М17 full {f(base)}, "
           f"нужное снижение {100 * (g - base) / base:+.2f} %.", ""]
    if not acc:
        out += ["Принятых ступеней нет (TR не прошла R2 на dev; по (50) цепочка S остановлена или не начата): full не считался, `.full`-строки в реестр не вносились.", "",
                "Ступени: " + "; ".join(f"`{S.label(k)}` — {verdict(d)}" for k, d in dec.items()) + ".", ""]
        return out
    rows = []
    for k in acc:
        files = S.files(k, "full", tuple(dec[k]["cfg"]["seeds"]))
        if not all(p.exists() for p in files):
            out += [f"`{S.label(k)}` принята, но ряд full ещё не посчитан (`run fullcalc {k}`)."]
            continue
        raw, es = chain.raw_of(k, "full")
        fin = cal.final_frames(raw, es, dec[k]["pick"], S.label(k))
        m = sel.m17_pair(raw, fin, S.H, "full")["M17"]
        gm = sel.m17_pair([geo_frames(fin)], [geo_frames(fin)], S.H, "full")["M17"]
        rows.append([S.label(k), dec[k]["pick"], f(m), f(gm), g, "да" if gm <= g else "нет", f"{100 * (g - gm) / g:+.1f}", f(dec[k]["dev"]["M17"])])
    if rows:
        out += tab(["версия", "КЛ", "М17 full (среднее потерь зёрен, (61))", "М17 full (геом. среднее прогнозов, как F2f)", "цель", "цель достигнута (геом.)", "S = 100·(цель − факт)/цель, %", "М17 dev"], rows) + [""]
    return out


def build(scope: str) -> str:
    return "\n".join(dev_text() if scope == "dev" else full_text()) + "\n"


def check(scope: str) -> int:
    ok = PATH[scope].exists() and PATH[scope].read_text() == build(scope)
    print(f"{PATH[scope].name}: " + ("совпадает с пересборкой" if ok else "РАСХОДИТСЯ с пересборкой"))
    return 0 if ok else 1


def main(a: list) -> int:
    if len(a) == 2 and a[0] in ("--write", "--check") and a[1] in PATH:
        if a[0] == "--check":
            return check(a[1])
        PATH[a[1]].write_text(build(a[1]))
        print(f"записан {PATH[a[1]].name}")
        return 0
    print("python3 -m models_v2.gl3v.t3c10.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
