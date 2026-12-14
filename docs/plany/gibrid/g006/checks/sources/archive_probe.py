"""Only frozen historical URLs. Metadata check, no panel construction."""
import csv
import hashlib
from urllib.parse import quote
import subprocess
import sys
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin

NCC = "https://www.nationalclearingcentre.ru/catalog/0701/"
DEP = "https://www.region-dk.ru/news/"
URLS = [NCC + key for key in ("1051", "2101", "2481", "2800", "3078", "6707")]
URLS += [DEP + "?y=2014"] + [DEP + f"?y={year}&q=MEET" for year in range(2015, 2020)]


QUERY = 'предстоящем корпоративном действии "Внеочередное общее собрание'
RECORDS = ("100558", "101446", "103311", "106054", "121114", "121430")
LEADS = [DEP + f"?y={year}&q=" + quote("собрание" if year == 2014 else QUERY)
         for year in range(2014, 2020)]


def norm(tag):
    return " ".join(tag.get_text(" ", strip=True).split())


def get(url):
    raw = subprocess.check_output(["curl", "-q", "--proto", "=https", "--max-time",
                                   "20", "-fsS", url])
    return BeautifulSoup(raw, "html.parser", from_encoding="utf-8")


def fetch(pair):
    i, url = pair
    page = get(url)
    if url.startswith(NCC):
        record = url
        stamp = norm(page.select_one("span.q-time"))
        title = norm(page.select_one("a.accordion-toggle"))
        body = norm(page.select_one("div.panel-body"))
    else:
        row = page.select_one("div.news-column-item")
        stamp = norm(row.select_one(".news-column-item-date"))
        link = row.select_one(".item-link[href]")
        record = urljoin(url, link["href"])
        title = norm(row.select_one(".news-column-item-title"))
        body = norm(row)
        if url in LEADS:
            if record != DEP + RECORDS[i % 6] + "/":
                raise ValueError(url)
            body = norm(get(record).select_one(".detail-news"))
    if str(2014 + i % 6) not in stamp or not title or not body:
        raise ValueError(url)
    signature = hashlib.sha256("\n".join((stamp, title, body)).encode()).hexdigest()
    return url, record, stamp, title, signature


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(fetch, enumerate(URLS + LEADS if "--leads" in sys.argv else URLS)))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("archive", "record", "displayed_time", "title", "normalized_sha256"))
    out.writerows(rows)
