"""Вспомогательная печать итогов K1 из docs/plany/kontr/A (G3, G4). python3 -m moex_volatility.kontr.pokazat"""
import pandas as pd

from . import dannye

A = dannye.KOREN / "docs" / "plany" / "kontr" / "A"
KL = ["dohodnost_pct", "ekspoziciya_pct", "sdelok_v_god", "prosadka_pct", "pribylnyh_pct", "sharpe_torg"]


def main():
    pd.set_option("display.width", 250)
    s = pd.read_csv(A / "A_SVODKA.csv")
    print(s.drop(columns=["prichina", "vosproizvedeno_bez_okrugleniya"]).round(6).to_string())
    p = pd.read_csv(A / "A_PO_BUMAGAM_GODAM.csv")
    p["year"] = p["year"].astype(str)
    god, vse = p[p.year != "2022-2025"], p[p.year == "2022-2025"]
    print("клеток (стратегия, бумага, год):", len(god), "полностью совпало:", int((god.sovpalo == god.n_kod).sum()))
    print("max |код − эталон| по бумага×год:", {k: float((god[k + "_kod"] - god[k + "_etalon"]).abs().max()) for k in KL})
    print("max |код − per_ticker_stats| по бумагам (34):", {k: float((vse[k + "_kod"] - vse[k + "_etalon"]).abs().max()) for k in KL})
    g4 = s[s["rashozhdenie_kod_minus_fajl"].notna()]
    print("G4 max |код − файл результатов|:", float(g4["rashozhdenie_kod_minus_fajl"].abs().max()),
          "; max |код − дневные ряды|:", float(s["rashozhdenie_kod_minus_dnevnye"].abs().max()))
    n = s["sovpadaet_s_napechatannym_posle_okrugleniya"]
    print("совпало с напечатанным:", int((n == True).sum()), "из", int(n.isin([True, False]).sum()))  # noqa: E712


if __name__ == "__main__":
    main()
