"""T1S2: компактная математическая спецификация рекомендованной версии по h (`SPEC_REKOM.md`) — из таблиц каталога и снимка `spec_refs.json` (ссылки файл:строка, закрытые числа)."""
from __future__ import annotations

import json
import re

import pandas as pd

from . import s2_spec as S

REFS = S.DOCS / "spec_refs.json"
LINES = {"rv_block": ("models_v2/gl3v/t1/feat.py", "def rv_block"), "rv_pos": ("models_v2/gl3v/t1/feat.py", "def rv_pos"), "lg": ("models_v2/gl3v/t1/feat.py", "def lg"),
         "x_of": ("models_v2/gl3v/t1s2/s2_calc.py", "def x_of"), "long_run": ("models_v2/gl3v/t1s2/s2_calc.py", "def long_run"), "anchor": ("models_v2/gl3v/t1s2/s2_calc.py", "def anchor"),
         "base_forecast": ("models_v2/gl3v/t1s2/s2_calc.py", "def base_forecast"), "select": ("models_v2/gl3v/t1s2/s2_calc.py", "def select"),
         "ols": ("models_v2/gl3v/t1/fit.py", "def ols"), "fit": ("models_v2/gl3v/t1/fit.py", "def fit("), "predict": ("models_v2/gl3v/t1/fit.py", "def predict"),
         "factor": ("models_v2/gl3v/kal/pit.py", "def factor"), "from_sums": ("models_v2/gl3v/kal/pit.py", "def _from_sums"), "split": ("models_v2/gl3v/common/wf.py", "def split"),
         "pairs": ("models_v2/gl3v/common/data.py", "def pairs"), "apply": ("models_v2/gl3v/t1s2/s2_spec.py", "def apply"), "build": ("models_v2/gl3v/t1s2/s2_spec.py", "def build")}
CAL = {"KL0": "c = 1", "KL1": r"c_d=\exp(s^2/2),\ s^2=\mathrm{Var}_{ddof=1}(e)", "KL2": r"c_d=\overline{\exp(e)}", "KL3": r"c_d=\overline{y/F}", "KL6": r"c_d=\exp(m_d)",
       "KL6b": r"c_d=\mathrm{EWMA}(y/F)"}
TERM = {"d": r"\beta_d\ln RV^d_{i,t}", "w": r"\beta_w\ln RV^w_{i,t}", "m": r"\beta_m\ln RV^m_{i,t}", "L": r"\delta\ln RV^L_{i,t}"}


def comps_of(name: str) -> list:
    return re.findall(r"[A-Z]\d", name[2:]) if name.startswith("Z.") else [name]


def find_lines() -> dict:
    out = {}
    for k, (path, pat) in LINES.items():
        text = (S.ROOT / path).read_text(encoding="utf-8").splitlines()
        out[k] = f"{path}:{next(i + 1 for i, x in enumerate(text) if pat in x)}"
    return out


def write_refs() -> None:
    """Снимок: строки определений в коде и закрытые числа сравнения текущей простейшей с точной (`T1/S/decision.json`, `STAT/NI_FIX.csv`)."""
    old = json.loads((S.ROOT / "docs/otchety/gl3v/T1/S/decision.json").read_text(encoding="utf-8"))["h1"]["steps"][0]
    ni = pd.read_csv(S.ROOT / "docs/otchety/gl3v/STAT/NI_FIX.csv")
    k6 = ni[(ni["h"] == 5) & (ni["simple_id"] == "T1-U5-K6x0") & (ni["exact_id"] == "T1-FULL-FINAL")].iloc[0]
    dec0 = json.loads((S.ROOT / "docs/otchety/gl3v/T1/S/decision.json").read_text(encoding="utf-8"))
    pick = lambda h, c: next(s for s in dec0[f"h{h}"]["steps"] if s.get("cand") == c)  # noqa: E731
    earlier = {"h1": {"cand": "S3 (без недельного члена)", **{k: pick(1, "S3")[k] for k in ("loss_pct", "upper90_pct")}},
               "h5": {"cand": "S1 (общий свободный член)", **{k: pick(5, "S1")[k] for k in ("loss_pct", "upper90_pct")}}}
    ni_cur = {"h1": {"id": "T1S.S1", "loss_pct": old["loss_pct"], "upper90_pct": old["upper90_pct"], "src": "T1/S/decision.json"},
              "h5": {"id": "T1-U5-K6x0", "loss_pct": float(k6["loss_pct"]), "upper90_pct": float(k6["upper90_pct"]), "src": "STAT/NI_FIX.csv"}}
    REFS.write_text(json.dumps({"lines": find_lines(), "current_vs_exact": ni_cur, "earlier_failed": earlier}, indent=1, ensure_ascii=False), encoding="utf-8")


def _why_not_simpler(steps: list) -> list:
    out = []
    for s in steps:
        if s["passed"]:
            continue
        bad = " и ".join(x for x, ok in (("(а) потеря > 0,5 %", not s["cond_a"]), ("(б) граница > 1,0 %", not s["cond_b"])) if ok)
        out.append(f"{s['cand']} (параметров {s['params']}): потеря {s['loss_pct']:.2f} %, граница {s['upper90_pct']:.2f} % — не выполнено {bad}")
    return out


def _version(T: dict, h: int) -> tuple:
    rec = T["dec"][f"h{h}"]["recommended"]
    if rec["current"]:
        return rec["cand"], S.base_spec(h), "KL1", None
    return rec["cand"], S.build(h, tuple(rec["comps"].split("+"))), rec["selected_kl"], rec


def _equation(sp: S.Spec) -> str:
    a = r"\alpha_i" if sp.het == "fe" else r"\alpha"
    return r"$$\ln(RV_{i,t+h}+\varepsilon)=" + a + "+" + "+".join(TERM[r] for r in sp.regs) + r"+u_{i,t},\qquad \varepsilon=10^{-10}.$$"


def one(T: dict, h: int, R: dict) -> list:
    name, sp, kl, rec = _version(T, h)
    cur = R["current_vs_exact"][f"h{h}"]
    ex, cu = T["ref"][f"h{h}.exact"], T["ref"][f"h{h}.current"]
    n_slope, n_icpt, n_cal = len(sp.regs), 17 if sp.het == "fe" else 1, S.CALIB0.get(kl, 1)
    refit = "раз в год" if sp.k == 1 else f"раз в {sp.k} года (шаги {', '.join(str(y) for y in range(S.ANCHOR0, 2026, sp.k))}; год теста прогнозируется моделью последнего шага ≤ года, 2026 — шагом 2025)"
    L = R["lines"]
    loss, upper = (cur["loss_pct"], cur["upper90_pct"]) if rec is None else (rec["loss_pct"], rec["upper90_pct"])
    m17_dev = cu["m17_dev"] if rec is None else rec["m17_simple"]
    fr = T["fr"][(T["fr"]["h"] == h) & (T["fr"]["cand"] == name)] if rec else T["fr"].iloc[0:0]
    m17_full = cu["m17_full"] if rec is None else float(fr["m17_full"].iloc[0])
    out = [f"## h = {h}: рекомендованная — `{name}` + {kl.replace('KL', 'КЛ')}" + (" (текущая простейшая, ни один кандидат не принят)" if rec is None else ""), "",
           f"**Признаки.** $RV^d_{{i,t}}=RV_{{i,t}}$, $RV^w_{{i,t}}=\\frac15\\sum_{{j=0}}^{{4}}RV_{{i,t-j}}$, $RV^m_{{i,t}}=\\frac1{{22}}\\sum_{{j=0}}^{{21}}RV_{{i,t-j}}$ — окна кончаются днём $t$; "
           f"$RV\\le0$ → последнее положительное значение бумаги (`{L['rv_pos']}`, `{L['rv_block']}`); $\\ln=\\ln\\max(\\cdot,10^{{-10}})$ (`{L['lg']}`)."
           + (f" $RV^L_{{i,t}}$ — среднее RV бумаги по всем её дням $\\le t$, не менее {S.LMIN} дней (`{L['long_run']}`)." if "L" in sp.regs else "") + f" Регрессоры и маска пригодных строк — `{L['x_of']}`.", "",
           "**Уравнение.** Цель — RV дня $t+h$ (пара $(t,\\,t^+=t+h$ сессий бумаги$)$, `" + L["pairs"] + "`):", _equation(sp), "",
           f"Оценка — МНК (sklearn) по пулу 17 бумаг, " + ("общий свободный член" if sp.het == "pool" else "свой свободный член бумаги (дамми)") + f": `{L['ols']}`, `{L['fit']}`. "
           f"Прогноз $F_{{i,t+h}}=c_d\\cdot\\exp(\\hat\\alpha+\\sum\\hat\\beta x)$ (`{L['predict']}`), калибровка {kl.replace('KL', 'КЛ')}: ${CAL[kl]}$, $e=\\ln(y/F)$ по парам с $t^+\\le d$, до 60 закрытых пар $c=1$ "
           f"(`{L['factor']}`, `{L['from_sums']}`); выбор калибровки на собственном ряде по правилу (24) — `{L['select']}`.", "",
           f"**Схема обучения.** Расширяющееся окно, режим `diss` (обучение — пары года $<a-1$ для шага $a$, `{L['split']}`), переобучение {refit} — `{L['anchor']}`, `{L['base_forecast']}`.", "",
           f"**Число параметров (43).** {n_slope} наклонов + {n_icpt} {'свободный член' if n_icpt == 1 else 'свободных членов'} + {n_cal} {'параметр калибровки' if n_cal else 'параметров калибровки'} = **{n_slope + n_icpt + n_cal}**; признаков {n_slope}; "
           f"переобучений за 2017–2025: {S.refits(sp.k)}; гиперпараметров: выбор КЛ" + (" и шаг переобучения" if sp.k > 1 else "") + " (карточка, разд. 5).", "",
           f"**Качество.** М17 dev {m17_dev:.4f} против точной {ex['m17_dev']:.4f}; М17 full {m17_full:.4f} против точной {ex['m17_full']:.4f} и цели {S.GOALS[h]:.3f} (full — просмотр).", "",
           "**Почему не проще.** " + ("; ".join(_why_not_simpler(T["dec"][f"h{h}"]["steps"])) or "более простых кандидатов нет")
           + f"; ранее закрыто (`T1/S/S_DEV.md`): {R['earlier_failed'][f'h{h}']['cand']} — потеря {R['earlier_failed'][f'h{h}']['loss_pct']:.2f} %, граница {R['earlier_failed'][f'h{h}']['upper90_pct']:.2f} %.", "",
           f"**Почему не сложнее.** Точная версия (FINAL + КЛ1, 25 + 1 параметров) на dev лучше не более чем на {max(0.0, loss):.2f} % при пороге 0,5 %; верхняя граница потери {upper:.2f} % при пороге 1,0 %"
           + (f" (`{cur['src']}`)." if rec is None else ".") + " Усложнение сверх этого не окупается (толкование (42))."]
    return out + [""]


def spec_md(T: dict) -> str:
    R = json.loads(REFS.read_text(encoding="utf-8"))
    out = ["# SPEC_REKOM — компактная спецификация рекомендованных HAR-J (h = 1, 5)", "",
           "Статус: **исследовательский результат, разработка; рекомендация по правилу (42) на dev, full — просмотр.** Формулы — по образцу `MAT/OPISANIYA.md`, разд. 1; числа — из `decision.json`, `inputs.json`, `timing.json`; "
           "ссылки `файл:строка` — снимок `spec_refs.json` (тест сверяет их с кодом).", ""]
    for h in S.HS:
        out += one(T, h, R)
    return "\n".join(out)
