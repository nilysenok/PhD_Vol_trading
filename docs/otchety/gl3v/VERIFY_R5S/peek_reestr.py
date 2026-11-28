"""Разведка реестра: строки res листа T1-S2 с code_sha и qlike_dev (только чтение)."""
import pandas as pd

P = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/REESTR.csv"
r = pd.read_csv(P, dtype=str)
s = r[r["id"].astype(str).str.startswith("T1-S2")]
s = s.assign(sha=s["code_sha"].str[:6])
print(s[s["kind"] == "res"][["id", "h", "scope", "sha", "qlike_dev", "time", "note"]].to_string())
print(s[(s["kind"] == "reg")].groupby(["sha", "h"]).size())
