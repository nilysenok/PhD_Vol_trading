"""Verify the NCC side of the historical pilot. Do not fetch any unknown ID."""
import csv
import hashlib
from pathlib import Path
import re
import subprocess

from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parent
BASE = "https://www.nationalclearingcentre.ru/catalog/0701/"
ALLOWED = ("1051", "2101", "2481", "2800", "3078", "6707")


def norm(tag):
    return " ".join(tag.get_text(" ", strip=True).split())


def require(condition, ident):
    if not condition:
        raise ValueError(ident)


def check(key, mapped, evidence):
    url = BASE + key
    raw = subprocess.check_output(["curl", "-q", "--proto", "=https", "--max-time",
                                   "20", "-fsS", url])
    page = BeautifulSoup(raw, "html.parser", from_encoding="utf-8")
    heading = page.select_one("a.accordion-toggle")
    block = page.select_one("div.panel-body")
    stamp = norm(page.select_one("span.q-time"))
    digest = hashlib.sha256("\n".join((stamp, norm(heading), norm(block))).encode())
    require(digest.hexdigest() == evidence[url]["normalized_sha256"], key)
    require(heading["href"] == "#item_19080", key)
    require(not block.select("a[href*='0701/']"), key)
    require(not [m for m in page.select("meta[property]") if "time" in str(m)], key)
    rows = [norm(tr) for tr in block.select("tr")]
    expected = [r for r in mapped if r["ncc_id"] == key]
    require(expected, key)
    for r in expected:
        require(r["eligible"] == "no" and r["version_known"] == "no", key)
        months = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
        year, month, day = map(int, r["ncc_display"].split("-"))
        require(stamp == f"{day} {months[month-1]} {year} г.", key)
        rates = re.findall(r"\d+", r["market_floor_pct"])
        if key == "2481":  # grouped columns of old rates then new rates
            rates = rates[::2] + rates[1::2]
        for ticker in r["equity_match"].split():
            candidates = [s for s in rows if ticker in s.split()]
            require(candidates, ticker)
            if rates:
                matched = [s for s in candidates if re.findall(r"(\d+)%", s) == rates]
                require(len(matched) == 1, ticker)
                for date in r["period"].split("/"):
                    if date != "?":
                        formatted = ".".join(reversed(date.split("-")))
                        require(formatted in matched[0].replace(" ", "") or
                                (key == "2481" and formatted in norm(block)), ticker)
    print(key, "NCC text matched")


if __name__ == "__main__":
    with (ROOT / "map.csv").open(encoding="utf-8") as f:
        mapped = list(csv.DictReader(f))
    require({r["ncc_id"] for r in mapped} == set(ALLOWED), "IDs")
    with (ROOT / "../../checks/sources/evidence.csv").open(encoding="utf-8") as f:
        evidence = {r["record"]: r for r in csv.DictReader(f)}
    for key in ALLOWED:
        check(key, mapped, evidence)
