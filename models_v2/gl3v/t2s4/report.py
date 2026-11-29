"""T2S4: отчёты S4_DEV.md и S4_FULL.md из рядов и решений (генератор; числа — только из рядов, мет и `decisions.json`).

python3 -W ignore -m models_v2.gl3v.t2s4.report --write|--check dev|full    (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
N — по строкам `T2S4.*` реестра (не по всей программе, класс № 178/215). Снимок входов — sha рядов, мет и решений листа.
"""
from __future__ import annotations

import sys

from models_v2.gl3v.common import m17
from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t2s4 import chain, diag, reg, sel, spec as S

PATH = {"dev": S.DOC / "S4_DEV.md", "full": S.DOC / "S4_FULL.md"}


def f(x, nd: int = 4) -> str:
    return f"{x:.{nd}f}"


def tab(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def inputs_sha() -> str:
    files = sorted(p for p in S.OUT.glob("*") if p.is_file() and p.suffix in (".parquet", ".json")) + list(S.BASE_FILES) + ([S.DECISIONS] if S.DECISIONS.exists() else [])
    return reg.sha_files(files)[:16]


def counts() -> tuple:
    rows = [r for r in reestr.read() if r["id"].startswith(S.PREFIX + ".")]
    return sum(r["kind"] == "reg" for r in rows), sum(r["kind"] == "res" for r in rows)


def verdict(d: dict) -> str:
    n = d["ni"]
    if d["accepted"]:
        return "принята (а и б)"
    return "не принята: " + ", ".join(t for t, ok in (("(а) потеря > 0,5 %", n["cond_a"]), ("(б) верхняя граница > 1,0 %", n["cond_b"])) if not ok)


def desc(k: str, d: dict) -> str:
    return S.CAND[k][1] + (f" (вершина DEPTH {d['tip']})" if d.get("tip") else "")


def dev_rows(base_m17: float) -> list:
    out = [[S.BASE_LABEL, "база: вход rv_m0, глубина 6, ES ≤ 51, переобучение раз в 2 года, 3 зерна", S.BASE_KL, f(base_m17), "—", "—", "—", "—", "—", "наиболее точная и рекомендованная (92)"]]
    for r in chain.status():
        d = r.get("decision")
        if d is None:
            out.append([f"{S.PREFIX}.{r['id']}", S.CAND[r["id"]][1], "—", "—", "—", "—", "—", "—", "—", r["status"]])
            continue
        n, st, pv = d["ni"], d["steady"], d.get("ni_prev")
        out.append([f"{S.PREFIX}.{r['id']}", desc(r["id"], d), d["pick"], f(d["dev"]["M17"]), f"{n['loss_pct']:+.3f}", f"{n['upper90_pct']:+.3f}", st["years_not_worse"], st["tickers_not_worse"],
                    f"{pv['loss_pct']:+.3f} / {pv['upper90_pct']:+.3f} (против {d['prev']})" if pv else "—", verdict(d)])
    return out


def shape_rows(ids: list) -> list:
    out = []
    for k in ids:
        paths = S.BASE_FILES if k == "K3" else S.files(k)
        s = diag.summary(paths, S.H)
        r = lambda c, nd=3: f"{s[c][0]:.{nd}f}–{s[c][1]:.{nd}f}"  # noqa: E731
        out.append([f"{S.PREFIX}.{k}" if k != "K3" else S.BASE_LABEL, r("distinct", 0), r("max_F_per_m0", 0), r("spearman"), r("decreasing"), r("slope"), r("r2")])
    return out


def done_ids() -> list:
    return [r["id"] for r in chain.status() if "decision" in r]


def dev_text() -> list:
    reg_n, res_n = counts()
    base = sel.m17_pair(chain.base_raw(), chain.base_fin(), S.H, "dev")["M17"]
    out = ["# S4_DEV — XGBoost h22 `K3`: глубина при одном входе и одно зерно, dev 2017–2021", "",
           f"Статус: исследовательский результат (потолок). Карточка `LIST_X22.md`, регистрация до счёта; строки реестра `T2S4.*`: reg {reg_n}, res {res_n}. Решение (42) на dev (строгое окно t⁺ ≤ 31.12.2021, "
           f"`stat.boot.ni_upper`, B = 2000, seed 2811, зёрна усредняются по (61)) — против базы K3 + КЛ0 (она же точная и рекомендованная, (92)). Ряды `data/regen/gl3v/U/T2S4/*`; снимок входов `{inputs_sha()}`. "
           "Запас до цели допустимой потерей не считается (Ж-316 п. 4). `n_jobs = 4` (распоряжение дирижёра; в карточке 1), вложение проверено побитно.", ""]
    out += tab(["версия", "что", "КЛ (выбор на своём ряде)", "М17 dev", "потеря против базы, %", "верхняя 90 %, %", "лет не хуже базы из 5", "бумаг не хуже базы из 17",
                "справочно: против последней принятой, потеря % / верхняя %", "вердикт (42)"], dev_rows(base)) + [""]
    out += ["Абляция формы прогноза (87, без порога): диапазоны по моделям «шаг × зерно» на dev. Одному rv_m0 всегда отвечает один F (колонка 3 = 1) у каждой версии — прогноз есть функция rv_m0:", ""]
    out += tab(["версия", "различных значений прогноза", "макс. значений F на одно rv_m0", "Spearman ln F ~ ln rv_m0", "доля убывающих соседних шагов", "наклон ln F по ln rv_m0", "R² линейной связи"], shape_rows(["K3"] + done_ids())) + [""]
    out += ["↺ Толкование карточки: S1 считается на K3 (шум зерна отдельно от глубины); Kc — вершина DEPTH + одно зерно, строится только при принятых вершине DEPTH и S1 (в таблице «не требуется» иначе).", "",
            "↺ `n_jobs = 4` вместо 1 в карточке (распоряжение дирижёра); побитное совпадение с рядом K3 подтверждено командой `run control`.", "",
            "Время одного обучения и прогноза SBER за год — медиана по моделям ряда, измерено при параллельной нагрузке других листов: порядок величин (см. таблицу сложности `S4_FULL.md`).", ""]
    return out


def by_year(raw: list, fin: list) -> dict:
    yr, _ = m17.m17_by_year(evalu.pair_L(raw, fin), ["a", "b"], list(S.YEARS))
    return {int(y): float(yr.loc[y, "a"]) for y in yr.index}


def version_rows(k: str, d: dict | None) -> dict:
    """Строка версии: M17 full, по годам, без HYDR, сложность. Только для базы и принятых (full — результат принятых, (70))."""
    from models_v2.gl3v.t2ust import calc as ucalc
    raw = chain.base_raw() if k == "K3" else chain.raw_of(k)
    fin = chain.base_fin() if k == "K3" else chain.fin_of(k)
    L = evalu.pair_L(raw, fin)
    return {"pick": "KL0" if k == "K3" else d["pick"], "full": sel.m17_pair(raw, fin, S.H, "full")["M17"], "dev": sel.m17_pair(raw, fin, S.H, "dev")["M17"], "years": by_year(raw, fin),
            "all": ucalc.mean_without(ucalc.q_by_ticker(L, "a", S.YEARS), None), "nohydr": ucalc.mean_without(ucalc.q_by_ticker(L, "a", S.YEARS), "HYDR"), "cx": chain.complexity(k)}


def full_text() -> list:
    dec = {r["id"]: r["decision"] for r in chain.status() if "decision" in r}
    ids = ["K3"] + [k for k in S.ORDER if k in dec and dec[k]["accepted"]]
    V = {k: version_rows(k, dec.get(k)) for k in ids}
    cx = {k: v["cx"] for k, v in V.items()}
    rec = chain.recommended(cx)
    g = S.GOAL
    out = ["# S4_FULL — XGBoost h22 `K3`: глубина и зерно, full 2017–2025", "",
           f"Статус: исследовательский результат (потолок). М17 full — только базы и принятых по (42) на dev (70); КЛ каждой версии выбрана на её собственном ряде по dev. Цель {g:.3f}. Снимок входов `{inputs_sha()}`. "
           "Не принятые на full не считались и не показаны.", ""]
    head = ["версия", "КЛ", "М17 full", "цель", "S = 100·(цель − факт)/цель, %", "цель достигнута", "М17 dev"] + [str(y) for y in S.YEARS]
    out += tab(head, [[S.BASE_LABEL if k == "K3" else f"{S.PREFIX}.{k}", v["pick"], f(v["full"]), f"{g:.3f}", f"{100 * (g - v['full']) / g:+.1f}", "да" if v["full"] <= g else "нет", f(v["dev"])] +
                      [f(v["years"][y], 3) for y in S.YEARS] for k, v in V.items()]) + [""]
    out += ["Сложность (43), (88): параметры = число листьев всех деревьев модели (среднее по моделям якорей и зёрен); время — медиана по моделям ряда (обучение) и прогноз SBER за год, `n_jobs = 4`, "
            "при параллельной нагрузке: порядок величин:", ""]
    out += tab(["версия", "входы", "глубина", "деревья ср.", "листьев на модель (мин–макс)", "моделей за 2017–2025", "время обучения модели, с", "время прогноза SBER за год, с", "М17 dev"],
               [[S.BASE_LABEL if k == "K3" else f"{S.PREFIX}.{k}", c["features"], c["depth"], f"{c['trees_mean']:.1f}", f"{c['leaves_model']:.0f} ({c['leaves_min']}–{c['leaves_max']})", c["n_models"],
                 f"{c['fit_sec']:.3f}", f"{c['pred_sec']:.4f}", f(V[k]["dev"])] for k, c in cx.items()]) + [""]
    out += ["М17 full и М17 full без HYDR (диагностика (45), просмотр (71)):", ""]
    out += tab(["версия", "М17 full (17 бумаг)", "М17 full без HYDR", "цель достигнута (17)", "без HYDR"], [[S.BASE_LABEL if k == "K3" else f"{S.PREFIX}.{k}", f(v["all"]), f(v["nohydr"]), "да" if v["all"] <= g else "нет",
                                                                                                         "да" if v["nohydr"] <= g else "нет"] for k, v in V.items()]) + [""]
    r, b = V[rec], V["K3"]
    ok_goal = [k for k in V if V[k]["full"] <= g]
    simple = min(ok_goal, key=lambda k: (round(cx[k]["leaves_model"]), cx[k]["features"], cx[k]["n_models"])) if ok_goal else None
    lab = lambda k: S.BASE_LABEL if k == "K3" else f"{S.PREFIX}.{k}"  # noqa: E731
    out += [f"Версии по Ж-316 п. 5: наиболее точная (92) — `{lab(min(V, key=lambda k: V[k]['dev']))}` (наименьший М17 dev среди базы и принятых); "
            f"простейшая, достигающая цели, — `{lab(simple) if simple else 'нет'}`.", ""]
    out += [f"**Рекомендованная: `{S.BASE_LABEL if rec == 'K3' else S.PREFIX + '.' + rec}`: М17 full {r['full']:.4f} при цели {g:.3f}** — " +
            (f"цель превзойдена на {100 * (g - r['full']) / g:.1f} % (принимается с фактическим результатом; запас допустимой потерей не считался)." if r["full"] <= g else "цель не достигнута."), "",
            f"Почему не проще: не принятые ступени — " + ("; ".join(f"`{S.PREFIX}.{k}` ({S.CAND[k][1]}): потеря {d['ni']['loss_pct']:+.3f} %, верхняя {d['ni']['upper90_pct']:+.3f} %, {verdict(d)}" for k, d in dec.items() if not d["accepted"]) or "таких нет") + ". "
            f"Почему не сложнее: база K3 даёт {cx['K3']['leaves_model']:.0f} листьев на модель против {cx[rec]['leaves_model']:.0f} у рекомендованной; "
            f"М17 dev {b['dev']:.4f} против {r['dev']:.4f} ({100 * (r['dev'] / b['dev'] - 1):+.2f} %); на full (просмотр (71), не основание решения) {b['full']:.4f} против {r['full']:.4f} ({100 * (r['full'] / b['full'] - 1):+.2f} %): "
            "год 2022 (М17 ≈ 5,3) определяет full, разность лет 2017–2021 и 2023–2025 в третьем знаке.", "",
            "↺ После расчёта всех ступеней правилась `chain.recommended` (ничья по листьям — до целого): sha кода ряда в реестре — до этой правки; ряды и решения (42) не затронуты (код выбора версии, не обучения).", ""]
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
    print("python3 -m models_v2.gl3v.t2s4.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
