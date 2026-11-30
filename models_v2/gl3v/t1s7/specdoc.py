"""T1S7: формулы версий и `SPEC_MIN.md` (минимально достаточная конструкция HAR-J h = 1 и h = 5); из таблиц каталога и снимка `spec_refs.json` (ссылки файл:строка).
Числа в тексте — только из `decision.json`, `inputs.json`, csv; в тексте генератора чисел результатов нет (№ 172)."""
from __future__ import annotations

import json

from models_v2.gl3v.kal import render
from models_v2.gl3v.t1s3 import s3_specdoc as SD3

from . import spec as S

f4, f2 = render._f, (lambda x: render._f(x, 2))
REFS = S.DOCS / "spec_refs.json"
LINES = SD3.LINES | {"s7_x_of": ("models_v2/gl3v/t1s7/calc.py", "def x_of"), "s7_ewma": ("models_v2/gl3v/t1s7/calc.py", "def ewma_rv"), "s7_groups": ("models_v2/gl3v/t1s7/calc.py", "def groups"),
                     "s7_model": ("models_v2/gl3v/t1s7/calc.py", "def _model"), "s7_build": ("models_v2/gl3v/t1s7/spec.py", "def build"), "s5_anchor": ("models_v2/gl3v/t1s5/calc.py", "def anchor"),
                     "s5_resid": ("models_v2/gl3v/t1s5/calc.py", "def resid_var")}
EWMA = r"\mathrm{EWMA}_\lambda(RV)_{i,t}=\frac{\sum_{k=0}^{t-t_0}\lambda^kRV_{i,t-k}}{\sum_{k=0}^{t-t_0}\lambda^k}"


def write_refs() -> None:
    """Снимок строк определений в коде: генератор в `--check` код не читает."""
    out = {}
    for k, (path, pat) in LINES.items():
        text = (S.ROOT / path).read_text(encoding="utf-8").splitlines()
        out[k] = f"{path}:{next(i + 1 for i, x in enumerate(text) if pat in x)}"
    REFS.write_text(json.dumps({"lines": out}, indent=1, ensure_ascii=False), encoding="utf-8")


def block(sp: S.Spec) -> str:
    if sp.rv == "d_wm":
        t = r"\beta_d\ln RV^d_{i,t}+\beta_{wm}\left(\ln RV^w_{i,t}+\ln RV^m_{i,t}\right)"
    elif sp.rv == "dwm_sum":
        t = r"\beta\left(\ln RV^d_{i,t}+\ln RV^w_{i,t}+\ln RV^m_{i,t}\right)"
    else:
        t = r"\beta\ln\mathrm{EWMA}_\lambda(RV)_{i,t}"
    return t + (r"+\gamma\ln J_{i,t}" if sp.jump else "")


def intercept(sp: S.Spec) -> str:
    return {"pool": r"\alpha", "fe": r"\alpha_i", "grp": r"\alpha_{g(i)}"}[sp.het]


def equation(sp: S.Spec) -> str:
    return r"$$\ln(RV_{i,t+" + str(sp.h) + r"}+\varepsilon)=" + intercept(sp) + "+" + block(sp) + r"+u_{i,t},\qquad \varepsilon=10^{-10}.$$"


def notes(sp: S.Spec) -> str:
    out = []
    if sp.rv == "ewma":
        out.append(f"$\\lambda={sp.lam}$ задано заранее, не подбирается; ${EWMA}$ — по дням от начала ряда бумаги до $t$ (adjust = True), RV ≤ 0 заменён последним положительным (Д4).")
    if sp.het == "grp":
        out.append(f"$g(i)$ — группа бумаги: бумаги упорядочены по среднему $\\ln(RV_{{i,t+{sp.h}}}+\\varepsilon)$ обучающих пар якоря (при равенстве — по тикеру) и разрезаны подряд на {sp.ng} групп (`numpy.array_split`); "
                   "состав групп пересчитывается при каждом переобучении только по обучающим парам.")
    return " ".join(out)


def forecast(sp: S.Spec, kl: str) -> str:
    """Прогноз RV (формула для диссертации)."""
    body = (intercept(sp) + "+" + block(sp)).replace(r"\beta", r"\hat\beta").replace(r"\gamma", r"\hat\gamma").replace(r"\alpha", r"\hat\alpha")
    if sp.sig:
        return (r"$$\hat F_{i,t+" + str(sp.h) + r"}=\exp\!\Big(" + body + r"+\tfrac12\hat\sigma^2\Big),\qquad \hat\sigma^2=\frac{1}{n-p}\sum_{k=1}^{n}\hat u_k^2,$$ "
                "где $\\hat u_k$ — остатки МНК в логарифмах на обучающей выборке якоря, $p$ — число оцененных коэффициентов со свободным членом.")
    hat = r"\hat F_{i,t+" + str(sp.h) + "}"
    if kl == "KL0":
        return "$$" + hat + r"=\exp\!\Big(" + body + r"\Big)$$ (без калибровки уровня)."
    return "$$" + hat + r"=c_d\exp\!\Big(" + body + r"\Big),\qquad " + SD3.CAL + f"$$ (калибровка {kl.replace('KL', 'КЛ')} по закрытым парам $t^+\\le d$)."


def refit_text(k: int) -> str:
    return f"раз в {k} {'год' if k == 1 else 'года'}, якоря {', '.join(str(y) for y in range(S.ANCHOR0, S.LAST_ANCHOR + 1, k))}; год теста прогнозируется моделью последнего якоря ≤ года"


def spec_of(name: str, h: int) -> S.Spec:
    return S.base_spec(h) if name == "BASE" else S.build(h, name)


def hsection(T: dict, h: int, L: dict) -> list:
    D, inp = T["dec"][f"h{h}"], T["inp"]
    rec, base = D["recommended"], D["base"]
    sp, sb = spec_of(rec["cand"], h), S.base_spec(h)
    kl = rec["selected_kl"]
    fr = T["fr"][(T["fr"]["cand"] == rec["cand"]) & (T["fr"]["h"] == h)]
    bf = inp["base_full"][str(h)]
    full = float(fr["m17_full"].iloc[0]) if len(fr) else bf["m17_full"]
    ex = inp["exact"][str(h)]
    out = [f"## h = {h}", "", f"Версия: `{rec['id']}`" + (" — упрощение сверх S5/C10 не принято (основа сохранена)" if rec["exhausted"] else "") + ". HAR без скачка — только контроль, не HAR-J (Ж-317 п. 2). "
           f"Идентификатор для выпуска (выпуск делает интегратор): `{rec['id']}`.", "", "### Модель после", "", equation(sp), "", forecast(sp, kl), ""]
    if notes(sp):
        out += [notes(sp), ""]
    out += [f"Признаки — окна RV, кончающиеся днём $t$, и $\\ln J_{{i,t}}$ (`{L['x_of']}`, `{L['s7_x_of']}`); МНК (sklearn) (`{L['fit']}`); цель — RV дня $t+{h}$ (`{L['pairs']}`). "
            f"Переобучение {refit_text(sp.k)} (`{L['s5_anchor']}`, `{L['s7_model']}`). Определение версии — `{L['s7_build']}`.", "", "### Модель до (действующая рекомендованная)", "", equation(sb), "", forecast(sb, bf["kl"]), "",
            "| что | точная (FINAL + КЛ1) | до (рекомендованная) | после |", "|---|---|---|---|",
            f"| признаков | 8 | {base['slopes']} | {rec['slopes']} |", f"| параметров | 26 | {base['params']} | {rec['params']} |", f"| гиперпараметров (заданных) | 0 | {base['hyper']} | {rec['hyper']} |",
            f"| компонентов (модель + слой КЛ) | — | {base['components']} | {rec['components']} |", f"| переобучений 2017–2025 | 9 | {base['refits']} | {rec['refits']} |",
            f"| М17 dev | {f4(ex['m17_dev'])} | {f4(base['m17_simple'])} | {f4(rec['m17_simple'])} |",
            f"| потеря / граница (42) против точной, % | — | {f2(base['loss_pct'])} / {f2(base['upper90_pct'])} | {f2(rec['loss_pct'])} / {f2(rec['upper90_pct'])} |",
            f"| потеря / граница (42) против «до», % | — | — | {f2(rec['r_loss_pct'])} / {f2(rec['r_upper90_pct'])} |",
            f"| М17 full (просмотр) | {f4(ex['m17_full'])} | {f4(bf['m17_full'])} | {f4(full)} |", f"| запас до цели {ex['goal']:.3f} на full | {f4(ex['goal'] - ex['m17_full'])} | {f4(ex['goal'] - bf['m17_full'])} | {f4(ex['goal'] - full)} |", ""]
    return out


def spec_md(T: dict) -> str:
    L = json.loads(REFS.read_text(encoding="utf-8"))["lines"]
    out = ["# SPEC_MIN — минимально достаточная HAR-J со скачком, h = 1 и h = 5 (T1S7)", "",
           "Статус: **исследовательский результат, разработка (dev, t⁺ ≤ 31.12.2021, шкала О, М17); full — просмотр (71).** Числа — из `decision.json`, `inputs.json`, csv; ссылки `файл:строка` — снимок `spec_refs.json`. "
           "Сильнейшая версия сохранена отдельно: «до» — рабочая рекомендованная версия до этого листа (ряды не перезаписаны).", ""]
    for h in S.HS:
        out += hsection(T, h, L)
    return "\n".join(out)
