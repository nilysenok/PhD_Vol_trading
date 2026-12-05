"""Лист В15-S0: свод аудита — сверка с М0 («135 из 211», `docs/otchety/m0/pit_changes.csv`) и с отчётом XGBoost; запись CSV в `docs/plany/lgbm/s0/`."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_s0 import proofs as PF, raw as RW, table as T

REPO = Path(__file__).resolve().parents[3]
DOC = REPO / "docs/plany/lgbm/s0"
M0 = REPO / "docs/otchety/m0/pit_changes.csv"
FMT = "%.6f"


def sverka(df: pd.DataFrame) -> pd.DataFrame:
    """По признаку: изменён ли в М0 (доля строк > 0) и мой вердикт по матрице диссертации; категория расхождения."""
    m = pd.read_csv(M0).rename(columns={"доля_строк_изменено": "m0_доля_изменено"})
    d = df[["признак", "источник", "вид", "вердикт", "причина"]].merge(m[["признак", "m0_доля_изменено"]], on="признак", how="left", validate="one_to_one")
    d["m0_помечен"] = (d["m0_доля_изменено"] > 0).map({True: "да", False: "нет"})
    leak = d["вердикт"] == "заглядывает"
    d["категория"] = "согласны: чист или не помечен"
    d.loc[leak & (d["m0_помечен"] == "да"), "категория"] = "согласны: заглядывает"
    d.loc[~leak & (d["m0_помечен"] == "да"), "категория"] = "М0 пометил, мой вердикт не «заглядывает»"
    d.loc[leak & (d["m0_помечен"] == "нет"), "категория"] = "заглядывает по моему тесту, М0 не пометил"
    return d


def reasons(d: pd.DataFrame) -> pd.DataFrame:
    """Почему М0 пометил, а тест не нашёл заглядывания: группы источник / вид и число признаков."""
    x = d[d["категория"].str.startswith("М0 пометил")]
    return x.groupby(["источник", "вид", "вердикт"]).size().reset_index(name="признаков")


def write_all(root, repo, doc: Path = DOC) -> dict:
    """Пересчёт и запись AUDIT_S0.csv, AUDIT_SVODKA.csv, AUDIT_SVERKA_M0.csv, AUDIT_DOKAZ.csv, AUDIT_METKI.csv; словарь чисел."""
    df, nums = T.build(root, repo)
    raw = RW.Raw(root)
    cu, kr = PF.cpi_us(root, raw), PF.key_rate(root, raw)
    sv = sverka(df)
    Path(doc).mkdir(parents=True, exist_ok=True)
    df.to_csv(doc / "AUDIT_S0.csv", index=False, float_format=FMT)
    T.summary(df).reset_index().to_csv(doc / "AUDIT_SVODKA.csv", index=False)
    sv.to_csv(doc / "AUDIT_SVERKA_M0.csv", index=False, float_format=FMT)
    pd.DataFrame([{"проверка": f"cpi_us: {k}", "значение": v} for k, v in cu.items()] + [{"проверка": f"key_rate_cbr: {k}", "значение": v} for k, v in kr.items()]).to_csv(doc / "AUDIT_DOKAZ.csv", index=False)
    PF.labels(raw).to_csv(doc / "AUDIT_METKI.csv", index=False, float_format=FMT)
    vc = df["вердикт"].value_counts().to_dict()
    return {**nums, "вердикт": vc, "pit_v3": df["вердикт_pit_v3"].value_counts().to_dict(), "чистых_S0": int((df["в_чистом_S0"] == "да").sum()), "условных_S0": int((df["в_условном_S0"] == "да").sum()),
            "М0_помечено": int((sv["m0_помечен"] == "да").sum()), "категории": sv["категория"].value_counts().to_dict(), "cpi_us": cu, "key_rate": kr}
