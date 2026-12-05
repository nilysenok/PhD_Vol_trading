"""G4: сверка значения признака на d с независимыми рядами листа В15-VNESH (data/regen/gl3v_lgbm/vneshnie/): VIX (FRED), Brent (EIA через FRED),
IMOEX и RVI (ISS), ключевая ставка (ЦБ), CNYRUB (порядок, ISS USD). Только dev. Допуски — GATES.md (T3)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prizn_lib as L  # noqa: E402

DATES = ["2020-01-14", "2020-01-21", "2020-02-10", "2020-02-27", "2020-03-10"]  # 2020-01-21 — после праздника в США (20.01), 02-10 — понедельник, 03-10 — после обвала нефти 09.03 (торгов в РФ 09.03 нет)
V = L.VNESH


def last_before(s: pd.Series, d: pd.Timestamp, strict: bool = True):
    s = s.dropna()
    s = s[s.index < d] if strict else s[s.index <= d]
    return (s.index[-1], float(s.iloc[-1])) if len(s) else (pd.NaT, np.nan)


def corr_shift(a: pd.Series, b: pd.Series, ks=(-2, -1, 0, 1)) -> dict:
    """Корреляция приращений ln a(d) с приращениями ln b(d+k) на календаре (k > 0 — b из будущего)."""
    da, db = np.log(a).diff(), np.log(b).diff()
    return {k: float(da.corr(db.shift(-k))) for k in ks}


def main() -> None:
    cal = L.calendar()
    cols = ["vix", "brent", "close_IMOEX", "close_RVI", "key_rate_cbr", "close_CNYRUB_TOM"]
    M = L.matrix_ext(cols).reindex(cal)
    fred = {n: L.csv_dev(V / f"fred_{n}.csv", "date").set_index("date")["value"] for n in ("VIXCLS", "DCOILBRENTEU")}
    iss = {n: L.csv_dev(V / f"iss_{n}_history.csv", "tradedate").set_index("tradedate")["close"] for n in ("RVI", "IMOEX", "USD000UTSTOM")}
    cbr_k = L.csv_dev(V / "cbr_keyrate_daily.csv", "date").set_index("date")["key_rate_percent"]
    cbr_usd = L.csv_dev(V / "cbr_usd_rub_official.csv", "date_of_rate").set_index("date_of_rate")["rub_per_usd"]
    rows = []
    for ds in DATES:
        d = pd.Timestamp(ds)
        for feat, src, sname, strict, shift, tol, rel in (
                ("vix", fred["VIXCLS"], "FRED VIXCLS", True, "−1 (дата США < d)", 0.01, False),
                ("brent", fred["DCOILBRENTEU"], "EIA Brent спот (FRED)", True, "−1 (дата < d); фьючерс против спота", 0.08, True),
                ("close_IMOEX", iss["IMOEX"], "ISS IMOEX close", False, "0 (закрытие d, 18:50)", 0.002, True),
                ("close_RVI", iss["RVI"], "ISS RVI close", False, "0 (закрытие d, 18:45–18:50)", 0.005, True),
                ("key_rate_cbr", cbr_k, "ЦБ, ключевая ставка", False, "0 (вступает в силу ≤ d)", 1e-9, False)):
            sd, sv = last_before(src, d, strict)
            v = float(M.loc[d, feat])
            diff = abs(v / sv - 1) if rel else abs(v - sv)
            rows.append({"признак": feat, "дата_d": ds, "значение_признака": v, "источник": sname, "значение_источника": sv,
                         "дата_источника": str(sd.date()), "объявленный_сдвиг": shift, "отклонение": round(diff, 6),
                         "допуск": tol, "совпало": "да" if diff <= tol else "нет"})
    t = pd.DataFrame(rows)
    L.OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(L.OUT / "G4_sverka_priznakov.csv", index=False, encoding="utf-8")
    print(t.to_string(index=False))
    agg = []
    # --- по всем датам dev ---
    f_strict = pd.Series([last_before(fred["VIXCLS"], d, True)[1] for d in cal], index=cal)
    f_same = pd.Series([last_before(fred["VIXCLS"], d, False)[1] for d in cal], index=cal)
    ok_s = ((M["vix"] - f_strict).abs() <= 0.01 + 1e-9)[f_strict.notna()]
    ok_0 = ((M["vix"] - f_same).abs() <= 0.01 + 1e-9)[f_same.notna()]
    agg.append(("vix = FRED VIX на последней дате США < d", f"{ok_s.mean():.4f}", f"дат {len(ok_s)}; для сравнения «дата ≤ d»: {ok_0.mean():.4f}"))
    b = fred["DCOILBRENTEU"].dropna()
    for name, strict in (("< d (объявлено)", True), ("≤ d (США-день d)", False)):
        s = pd.Series([last_before(b, d, strict)[1] for d in cal], index=cal)
        agg.append((f"brent: корреляция Δln с EIA «{name}» (спот, лаг 0)", f"{np.log(M['brent']).diff().corr(np.log(s).diff()):.4f}", "фьючерс против спота"))
    for k, c in corr_shift(M["brent"], pd.Series([last_before(b, d, True)[1] for d in cal], index=cal)).items():
        agg.append((f"brent: сдвиг EIA на k={k} шагов календаря вперёд", f"{c:.4f}", "пик должен быть при k = 0"))
    for n, feat, tol in (("IMOEX", "close_IMOEX", 0.002), ("RVI", "close_RVI", 0.005)):
        s = pd.Series([last_before(iss[n], d, False)[1] if d in iss[n].index else np.nan for d in cal], index=cal)
        ok = ((M[feat] / s - 1).abs() <= tol)[s.notna()]
        agg.append((f"{feat} = ISS close(d), допуск {tol:.1%}", f"{ok.mean():.4f}", f"дат {len(ok)}; вне допуска {int((~ok).sum())}"))
        for k, c in corr_shift(M[feat], s.reindex(cal)).items():
            agg.append((f"{feat}: корреляция Δln с ISS на k={k}", f"{c:.4f}", "пик должен быть при k = 0"))
    ks = pd.Series([last_before(cbr_k, d, False)[1] for d in cal], index=cal)
    okk = ((M["key_rate_cbr"] - ks).abs() < 1e-9)[ks.notna()]
    agg.append(("key_rate_cbr = ЦБ на d (≤ d)", f"{okk.mean():.4f}", f"дат {len(okk)}; не равно {int((~okk).sum())}"))
    usd = pd.Series([last_before(iss["USD000UTSTOM"], d, False)[1] if d in iss["USD000UTSTOM"].index else np.nan for d in cal], index=cal)
    cb = pd.Series([last_before(cbr_usd, d, False)[1] for d in cal], index=cal)
    for k, c in corr_shift(M["close_CNYRUB_TOM"], usd).items():
        agg.append((f"close_CNYRUB_TOM против USD/RUB (ISS, вечерний close): k={k}", f"{c:.4f}", "CNY/RUB ≠ USD/RUB: порядок; пик при k = 0 допустим, при k = +1 — нет"))
    for k, c in corr_shift(M["close_CNYRUB_TOM"], cb).items():
        agg.append((f"close_CNYRUB_TOM против USD/RUB (ЦБ, Date=d): k={k}", f"{c:.4f}", "курс ЦБ Date=d отражает рынок d−1: пик при k = −1 ожидаем"))
    a = pd.DataFrame(agg, columns=["проверка", "значение", "примечание"])
    a.to_csv(L.OUT / "G4_sovpadeniya_dev.csv", index=False, encoding="utf-8")
    print(a.to_string(index=False))


if __name__ == "__main__":
    main()
