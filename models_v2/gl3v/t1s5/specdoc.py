"""T1S5: формулы версий и `SPEC_MIN.md` (минимально достаточная конструкция HAR-J h = 1); из таблиц каталога и снимка `spec_refs.json` (ссылки файл:строка)."""
from __future__ import annotations

import json

from models_v2.gl3v.kal import render
from models_v2.gl3v.t1s3 import s3_specdoc as SD3
from . import spec as S

f4 = render._f
REFS = S.DOCS / "spec_refs.json"
LINES = SD3.LINES | {"s5_x_of": ("models_v2/gl3v/t1s5/calc.py", "def x_of"), "s5_model": ("models_v2/gl3v/t1s5/calc.py", "def _model"), "s5_anchor": ("models_v2/gl3v/t1s5/calc.py", "def anchor"),
                     "s5_resid": ("models_v2/gl3v/t1s5/calc.py", "def resid_var"), "s5_combine": ("models_v2/gl3v/t1s5/calc.py", "def combine_wm"), "s5_build": ("models_v2/gl3v/t1s5/spec.py", "def build")}


def write_refs() -> None:
    """Снимок строк определений в коде: генератор в `--check` код не читает."""
    out = {}
    for k, (path, pat) in LINES.items():
        text = (S.ROOT / path).read_text(encoding="utf-8").splitlines()
        out[k] = f"{path}:{next(i + 1 for i, x in enumerate(text) if pat in x)}"
    REFS.write_text(json.dumps({"lines": out}, indent=1, ensure_ascii=False), encoding="utf-8")


def terms(sp: S.Spec) -> str:
    t = [r"\beta_d\ln RV^d_{i,t}"]
    t += [r"\beta_{wm}\left(\ln RV^w_{i,t}+\ln RV^m_{i,t}\right)"] if sp.wm else [r"\beta_w\ln RV^w_{i,t}", r"\beta_m\ln RV^m_{i,t}"]
    return "+".join(t + [r"\gamma\ln J_{i,t}"])


def equation(sp: S.Spec) -> str:
    return r"$$\ln(RV_{i,t+1}+\varepsilon)=\alpha+" + terms(sp) + r"+u_{i,t},\qquad \varepsilon=10^{-10}.$$"


def forecast(sp: S.Spec, kl: str) -> str:
    """Прогноз RV (формула для диссертации)."""
    if sp.sig:
        return (r"$$\hat F_{i,t+1}=\exp\!\Big(\hat\alpha+" + terms(sp).replace(r"\beta", r"\hat\beta").replace(r"\gamma", r"\hat\gamma") + r"+\tfrac12\hat\sigma^2\Big),\qquad "
                r"\hat\sigma^2=\frac{1}{n-p}\sum_{k=1}^{n}\hat u_k^2,$$ где $\hat u_k$ — остатки МНК в логарифмах на обучающей выборке якоря, $p$ — число оцененных коэффициентов с свободным членом.")
    return (r"$$\hat F_{i,t+1}=c_d\exp\!\Big(\hat\alpha+" + terms(sp).replace(r"\beta", r"\hat\beta").replace(r"\gamma", r"\hat\gamma") + r"\Big),\qquad "
            + SD3.CAL.replace(r"c_d=\exp(s^2/2),\ ", r"c_d=\exp(s^2/2),\ ") + r"$$ (калибровка " + kl.replace("KL", "КЛ") + r" по закрытым парам $t^+\le d$).")


def refit_text(k: int) -> str:
    return f"раз в {k} года, якоря {', '.join(str(y) for y in S.anchors(k))}; год теста прогнозируется моделью последнего якоря ≤ года (2026 — якорем 2025)"


def spec_md(T: dict) -> str:
    L = json.loads(REFS.read_text(encoding="utf-8"))["lines"]
    D, ex = T["dec"]["h1"], T["inp"]["exact_h1"]
    rec = D["recommended"]
    sp = S.build(S.comps_of(rec["cand"]) if rec["cand"] != "R1" else ())
    kl = rec["selected_kl"]
    fr = T["fr"][T["fr"]["cand"] == rec["cand"]]
    full = f4(float(fr["m17_full"].iloc[0])) if len(fr) else f4(T["inp"]["r1_full"]["m17_full"])
    out = ["# SPEC_MIN — минимально достаточная HAR-J со скачком, h = 1 (T1S5)", "",
           "Статус: **исследовательский результат, разработка (dev, t⁺ ≤ 31.12.2021, шкала О, М17); full — просмотр.** Числа — из `decision.json`, `inputs.json`; ссылки `файл:строка` — снимок `spec_refs.json`.", "",
           f"Версия: `{rec['id']}`" + (" (упрощение сверх S4 исчерпано)" if rec["exhausted"] else "") + f". HAR без скачка — только контроль, не HAR-J (Ж-317 п. 2). Идентификатор для выпуска (выпуск делает интегратор): `{rec['id']}`.", "",
           "### Модель", "", equation(sp), "", forecast(sp, kl), "",
           f"Признаки — окна RV, кончающиеся днём $t$, и $\\ln J_{{i,t}}$ (`{L['x_of']}`, `{L['s5_x_of']}`); МНК (sklearn), пул 17 бумаг, общий свободный член (`{L['fit']}`); цель — RV дня $t+1$ (`{L['pairs']}`). "
           f"Переобучение {refit_text(sp.k)} (`{L['s5_anchor']}`, `{L['s5_model']}`). " + (f"$\\hat\\sigma^2$ — `{L['s5_resid']}`. " if sp.sig else "") + (f"Сумма логарифмов — `{L['s5_combine']}`. " if sp.wm else "") + f"Определение версии — `{L['s5_build']}`.", "",
           "| что | точная (FINAL + КЛ1) | R1 + КЛ1 (S4) | рекомендованная |", "|---|---|---|---|",
           f"| признаков | 8 | 4 | {S.n_slopes(sp)} |", f"| параметров | 26 | 6 | {rec['params']} |", f"| компонентов (модель + слой КЛ) | — | 2 | {rec['components']} |",
           f"| переобучений 2017–2025 | 9 | 5 | {rec['refits']} |", f"| М17 dev | {f4(ex['m17_dev'])} | {f4(T['inp']['r1_s4']['m17_simple'])} | {f4(rec['m17_simple'])} |",
           f"| потеря / граница (42), % | — | {T['inp']['r1_s4']['loss_pct']:.2f} / {T['inp']['r1_s4']['upper90_pct']:.2f} | {rec['loss_pct']:.2f} / {rec['upper90_pct']:.2f} |",
           f"| М17 full (просмотр) | {f4(ex['m17_full'])} | {f4(T['inp']['r1_full']['m17_full'])} | {full} |", "", f"Цель на full {ex['goal']:.3f}.", ""]
    return "\n".join(out)
