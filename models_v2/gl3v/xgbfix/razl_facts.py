"""Лист Р, дополнение 04.12 (круг 2): значения для шаблонов `{…}` в описании узлов (`razl_spec`) — из params json, служебных json, S2_FULL.md и отчёта о внешних данных.

В тексте генератора нет вписанных чисел, которые есть в данных: `fill` подставляет их при сборке; нет значения — отказ (KeyError), не пустая строка.
"""
from __future__ import annotations

import re

from . import razl_data as D, razl_files as F, razl_src as SRC


def dec(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}g}".replace(".", ",")


def spec_facts() -> dict:
    """Факты для шаблонов узлов: гиперпараметры печатного ряда и HP-H0, потолки ES, число входов исходной матрицы, заглядывание вперёд, сложность узлов 2–3, зёрна."""
    from models_v2.gl3v.t2.spec import H0  # noqa: PLC0415
    ph, lk = D.print_hp(), SRC.leak_facts()
    s2, s3 = SRC.s2_complexity("T2U.Kv.r2"), SRC.s2_complexity("T2S2.D1")
    cap1 = int(re.search(r"\d+", F.load(F.META["T2FULLR2"])["spec"]["trees"]).group(0))  # «es1000» в spec служебного json T2-FULL.r2
    return {"p_depth": ph["max_depth"], "p_lr": dec(ph["learning_rate"]), "p_mcw": ph["min_child_weight"], "p_alpha": dec(ph["reg_alpha"]), "p_trees": ph["n_estimators"],
            "p_es": ph["early_stopping_rounds"], "p_seed": ph["random_state"],
            "h0_depth": H0["max_depth"], "h0_lr": dec(H0["learning_rate"]), "h0_sub": dec(H0["subsample"]), "h0_col": dec(H0["colsample_bytree"]), "h0_mcw": H0["min_child_weight"],
            "h0_alpha": dec(H0["reg_alpha"]), "h0_lambda": dec(H0["reg_lambda"]), "cap1": cap1, "cap4": D.meta("K2")["cap"],
            "n_all": len(F.load("UPR8/UPR8.XG1.I120_dev_s42.json")["features_all"]), "leaky": lk["leaky"], "total": lk["total"],
            "leak_src": f"{SRC.LEAK_DOC}:{lk['line_summary']}, {lk['table_first']}–{lk['table_last']}",
            "leaves2": s2["листья"], "leaves3": s3["листья"], "trees2": s2["деревья"].split()[0].replace(".", ","), "trees3": s3["деревья"].split()[0].replace(".", ","),
            "seeds3": f"{len(D.SEEDS)} ({D.SEEDS[0]}–{D.SEEDS[-1]})"}


def fill(spec: dict, facts: dict) -> dict:
    """Копия описания узла с подставленными фактами во всех строковых полях; значение шаблона не найдено — KeyError."""
    return {k: v.format(**facts) if isinstance(v, str) else v for k, v in spec.items()}
