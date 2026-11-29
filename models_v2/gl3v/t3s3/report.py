"""T3S3: отчёты S3_DEV.md и S3_FULL.md из рядов и решений (генератор; числа — только из рядов, мет и `S3_DECISIONS.json`).

python3 -W ignore -m models_v2.gl3v.t3s3.report --write|--check dev|full    (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
N — по строкам `T3S3.*` реестра (класс № 178/215). Снимок входов — sha рядов, мет и решений листа.
"""
from __future__ import annotations

import sys

from models_v2.gl3v.common import m17, reestr
from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s4.report import f, tab, verdict
from models_v2.gl3v.t3s3 import chain, spec as S

PATH = {"dev": S.DOC / "S3_DEV.md", "full": S.DOC / "S3_FULL.md"}
YEARS = S.DEV_YEARS + S.ADD_YEARS


def inputs_sha() -> str:
    files = sorted(p for p in S.OUT.glob("T3S3.*") if p.is_file() and p.suffix in (".parquet", ".json")) + [p for v in S.BASE_FILES.values() for p in v] + ([S.DECISIONS] if S.DECISIONS.exists() else [])
    return reg.sha_files(files)[:16]


def counts() -> tuple:
    rows = [r for r in reestr.read() if r["id"].startswith(S.PREFIX + ".")]
    return sum(r["kind"] == "reg" for r in rows), sum(r["kind"] == "res" for r in rows)


def by_year(raw: list, fin: list, years) -> dict:
    yr, _ = m17.m17_by_year(evalu.pair_L(raw, fin), ["a", "b"], list(years))
    return {int(y): float(yr.loc[y, "a"]) for y in yr.index}


def dev_rows(base_m17: float) -> list:
    out = [[S.BASE_LABEL, "база: 23 признака, общие HP, ES (patience 50, блок Y−2…Y−1), переобучение раз в 2 года, 3 зерна", S.BASE_KL, f(base_m17), "—", "—", "—", "—", "—", "точная и рекомендованная (92)"]]
    for r in chain.status():
        d = r.get("decision")
        if d is None:
            out.append([S.label(r["id"]), S.CAND[r["id"]][0], "—", "—", "—", "—", "—", "—", "—", r["status"]])
            continue
        n, st, pv = d["ni"], d["steady"], d.get("ni_prev")
        vd = "диагностика, без решения (87): " + ("(а) и (б) выполнены бы" if n["cond_a"] and n["cond_b"] else "(а) и (б) не выполнены бы") if r["id"] == "ABL" else verdict(d)
        out.append([S.label(r["id"]), S.CAND[r["id"]][0], d["pick"], f(d["dev"]["M17"]), f"{n['loss_pct']:+.3f}", f"{n['upper90_pct']:+.3f}", st["years_not_worse"], st["tickers_not_worse"],
                    f"{pv['loss_pct']:+.3f} / {pv['upper90_pct']:+.3f} (против {d['prev']})" if pv else "—", vd])
    return out


def abl_text() -> list:
    """Абляция (87, без порога): годы dev и разделение эффектов «без ES» и «больше свежих данных» (G250 против ABL)."""
    d = chain._dec()
    ids = [k for k in ("G250", "ABL") if k in d]
    if "G250" not in d or "ABL" not in d:
        return []
    cols = {"R2": by_year(chain.base_raw(), chain.base_fin(), S.DEV_YEARS)} | {k: by_year(chain.raw_of(k), chain.fin_of(k), S.DEV_YEARS) for k in ids}
    g = d["ABL"]["g250_vs_abl"]
    return ["Абляция (87, без порога): М17 по годам dev (КЛ каждой версии выбрана на G250 для ABL; база — R2 + КЛ1):", "",
            *tab(["год"] + [S.label("B" if k == "R2" else k) for k in cols], [[y] + [f(cols[k][y], 3) for k in cols] for y in S.DEV_YEARS]), "",
            f"Разделение эффектов: G250 против ABL (одни 250 деревьев; разница — только бывший блок ES в обучении): потеря {g['loss_pct']:+.3f} %, верхняя граница {g['upper90_pct']:+.3f} % "
            f"({'положительная потеря: два свежих года в обучении ухудшают G250 против ABL — эффект «больше свежих данных» отрицателен' if g['loss_pct'] > 0 else 'отрицательная потеря: два свежих года в обучении помогают'}). "
            "ABL против R2 — эффект «без ES» при том же составе обучения: строка ABL таблицы выше.", ""]


def dev_text() -> list:
    reg_n, res_n = counts()
    base = sel.m17_pair(chain.base_raw(), chain.base_fin(), S.H, "dev")["M17"]
    out = ["# S3_DEV — LightGBM h5 `T3S2.R2`: деревья без ранней остановки и одно зерно, dev 2017–2021", "",
           f"Статус: исследовательский результат (потолок). Карточка `LIST_L5.md`, регистрация до счёта; строки реестра `T3S3.*`: reg {reg_n}, res {res_n}. Решение (42) на dev (строгое окно t⁺ ≤ 31.12.2021, `stat.boot.ni_upper`, "
           f"B = 2000, seed 2811, зёрна усредняются по (61)) — против базы `T3S2.R2` + КЛ1 (она же точная и рекомендованная, (92)). Ряды `data/regen/gl3v/T3/T3S3.*`; снимок входов `{inputs_sha()}`. "
           "Запас до цели допустимой потерей не считается (Ж-316 п. 4). LightGBM `n_jobs = 4` (распоряжение дирижёра; в карточке 1), вложение проверено побитно.", ""]
    out += tab(["версия", "что", "КЛ (выбор на своём ряде)", "М17 dev", "потеря против базы, %", "верхняя 90 %, %", "лет не хуже базы из 5", "бумаг не хуже базы из 17",
                "справочно: против последней принятой, потеря % / верхняя %", "вердикт (42)"], dev_rows(base)) + [""] + abl_text()
    out += ["↺ `n_jobs = 4` вместо 1 в карточке (распоряжение дирижёра); побитное совпадение с `T3S2.R2` подтверждено командой `run control`.", "",
            "↺ ABL регистрируется отдельной парой без калибровочных пар (диагностика, решения нет); калибровка у ABL — вариант, выбранный на G250.", ""]
    return out


def version(k: str, d: dict | None) -> dict:
    """Строка версии: М17 full и dev, по годам, без HYDR, сложность. Только база и принятые (full — результат принятых, (70))."""
    from models_v2.gl3v.t2ust import calc as ucalc
    if k == "B":
        raw, fin, pick = chain.base_raw("full"), chain.base_fin("full"), S.BASE_KL
    else:
        raw, fin, pick = chain.raw_of(k, "full"), chain.fin_of(k, "full"), d["pick"]
    L = evalu.pair_L(raw, fin)
    return {"pick": pick, "full": sel.m17_pair(raw, fin, S.H, "full")["M17"], "dev": sel.m17_pair(raw, fin, S.H, "dev")["M17"], "years": by_year(raw, fin, YEARS),
            "all": ucalc.mean_without(ucalc.q_by_ticker(L, "a", YEARS), None), "nohydr": ucalc.mean_without(ucalc.q_by_ticker(L, "a", YEARS), "HYDR"), "cx": chain.complexity(k)}


def full_text() -> list:
    dec = {r["id"]: r["decision"] for r in chain.status() if "decision" in r and r["status"] in ("принята", "не принята")}
    V = {k: version(k, dec.get(k)) for k in ["B"] + [k for k in dec if dec[k]["accepted"]]}
    cx = {k: v["cx"] for k, v in V.items()}
    rec, g = chain.recommended(cx), S.GOAL
    lab = lambda k: S.label(k)  # noqa: E731
    out = ["# S3_FULL — LightGBM h5 `T3S2.R2`: деревья без ранней остановки и одно зерно, full 2017–2025", "",
           f"Статус: исследовательский результат (потолок). М17 full — только базы и принятых по (42) на dev (70); КЛ каждой версии выбрана на её собственном ряде по dev. Цель {g:.3f}. Снимок входов `{inputs_sha()}`. "
           "Не принятые на full не считались и не показаны.", ""]
    out += tab(["версия", "КЛ", "М17 full", "цель", "S = 100·(цель − факт)/цель, %", "цель достигнута", "М17 dev"] + [str(y) for y in YEARS],
               [[lab(k), v["pick"], f(v["full"]), f"{g:.3f}", f"{100 * (g - v['full']) / g:+.1f}", "да" if v["full"] <= g else "нет", f(v["dev"])] + [f(v["years"][y], 3) for y in YEARS] for k, v in V.items()]) + [""]
    out += ["Сложность (43), (88): параметры = число листьев всех деревьев модели; «шаг 2021» — модель шага 2021, зерно 42 (переобучение при измерении); время — медиана по моделям ряда (обучение) и прогноз SBER за год, "
            "`n_jobs = 4`, при параллельной нагрузке: порядок величин:", ""]
    out += tab(["версия", "входы", "деревьев ср. (мин–макс)", "листьев модели шага 2021", "листьев на модель ср. (мин–макс)", "обучающих строк шага 2021", "моделей на зерно", "зёрна", "время обучения, с", "время прогноза SBER за год, с", "М17 dev"],
               [[lab(k), c["features"], f"{c['trees_mean']:.1f} ({c['trees_min']}–{c['trees_max']})", c["leaves_2021"], f"{c['leaves_model']:.0f} ({c['leaves_min']}–{c['leaves_max']})", c["n_fit_2021"], c["n_models"], c["seeds"],
                 f"{c['fit_sec']:.3f}", f"{c['pred_sec']:.4f}", f(V[k]["dev"])] for k, c in cx.items()]) + [""]
    out += ["М17 full и М17 full без HYDR (диагностика (45), просмотр (71)):", ""]
    out += tab(["версия", "М17 full (17 бумаг)", "М17 full без HYDR", "цель достигнута (17)", "без HYDR"], [[lab(k), f(v["all"]), f(v["nohydr"]), "да" if v["all"] <= g else "нет", "да" if v["nohydr"] <= g else "нет"] for k, v in V.items()]) + [""]
    r, b = V[rec], V["B"]
    ok_goal = [k for k in V if V[k]["full"] <= g]
    simple = min(ok_goal, key=lambda k: chain.simple_key(cx[k])) if ok_goal else None
    out += [f"Версии по Ж-316 п. 5: наиболее точная (92) — `{lab(min(V, key=lambda k: V[k]['dev']))}` (наименьший М17 dev среди базы и принятых); простейшая, достигающая цели, — `{lab(simple) if simple else 'нет'}`.", "",
            f"**Рекомендованная: `{lab(rec)}`: М17 full {r['full']:.4f} при цели {g:.3f}** — " +
            (f"цель превзойдена на {100 * (g - r['full']) / g:.1f} % (принимается с фактическим результатом; запас допустимой потерей не считался)." if r["full"] <= g else "цель не достигнута."), "",
            "Почему не проще: не принятые ступени — " + ("; ".join(f"`{lab(k)}` ({S.CAND[k][0]}): потеря {d['ni']['loss_pct']:+.3f} %, верхняя {d['ni']['upper90_pct']:+.3f} %, {verdict(d)}" for k, d in dec.items() if not d["accepted"]) or "таких нет") + ". "
            f"Почему не сложнее: база — {cx['B']['leaves_model']:.0f} листьев на модель при {cx['B']['seeds']} зёрнах, то есть {cx['B']['leaves_model'] * cx['B']['seeds']:.0f} листьев всех деревьев версии; "
            f"рекомендованная — {cx[rec]['leaves_model']:.0f} на модель при {cx[rec]['seeds']} зёрнах, {cx[rec]['leaves_model'] * cx[rec]['seeds']:.0f} всех деревьев; "
            f"М17 dev {b['dev']:.4f} против {r['dev']:.4f} ({100 * (r['dev'] / b['dev'] - 1):+.2f} %); на full (просмотр (71), не основание решения) {b['full']:.4f} против {r['full']:.4f} ({100 * (r['full'] / b['full'] - 1):+.2f} %).", ""]
    return out


def build(scope: str) -> str:
    return "\n".join(dev_text() if scope == "dev" else full_text())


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
    print("python3 -m models_v2.gl3v.t3s3.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
