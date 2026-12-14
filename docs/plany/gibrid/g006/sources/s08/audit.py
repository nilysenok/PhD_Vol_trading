"""S08-M, approved CARD.md. Only title, evidence dates and structural metadata."""
import calendar
import csv
import hashlib
import re
import time
from datetime import date, datetime
from pathlib import Path
import requests
import pymupdf

MONTHS = list(calendar.month_name)[1:]
ORIGIN = "https://www.eia.gov/outlooks/steo/archives/"
MONTH = r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
MD = MONTH + r"\s+(?:0?[1-9]|[12]\d|3[01])\b(?!\s*%)(?:,?\s+20\d\d\b)?"
DT = re.compile(MD + r"|\b(?:\d{1,2}/\d{1,2}/(?:20)?\d{2}|20\d\d-\d\d-\d\d)\b", re.I)
HIT = re.compile(r"\b(?:releas|publish|issu|post|updat|revis|correct|amend|errat|original|supersed|replac|chang)\w*", re.I)
TITLE = re.compile(r"short[- ]*term energy outlook|\bSTEO\b", re.I)
END = re.compile(r"(?:5|five)[- ]+(?:trading )?days?(?: period)? (?:ending|ended|through)\s+(" + MD + r")", re.I)
PRE = re.compile(r"(?m)^(\w+\.pdf)  ([a-f0-9]{64})$")
DOC = "slot state source pages empty sha256 size created modified order reviewed prior".split()
LOG = "slot url attempt http".split()
EV = "slot page kind evidence dates".split()


def names(slot):
    year, m = map(int, slot.split("-"))
    if not (2014 <= year <= 2019 and 1 <= m <= 12):
        raise ValueError(slot)
    prefix = MONTHS[m-1][:3].lower()
    for part in ([prefix, "sept"] if m == 9 else [prefix]):
        for token in (part, part.title()):
            yield ORIGIN + token + str(year)[2:] + ".pdf"


def norm(t):
    t = t.replace("\xad", "").translate(str.maketrans("‐‑‒–—−", "------"))
    t = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", t)
    return " ".join(t.split())


def cover(slot, text):
    y, m = map(int, slot.split("-"))
    title = re.search("short[- ]*term energy outlook", text, re.I)
    stamp = re.compile(r"\b" + MONTHS[m-1] + r"\s+" + str(y) + r"\b", re.I)
    if not title or not stamp.search(text[:300]):
        return False
    return True


def timestamp(raw):
    s = re.sub("[':]", "", (raw or "").removeprefix("D:"))
    if not re.fullmatch(r"\d{14}(?:Z|[+-]\d{4})?", s):
        return None
    return datetime.strptime(s, "%Y%m%d%H%M%S" + ("%z" if len(s)>14 else ""))


def date_text(t):
    return "|".join(dict.fromkeys(x.group() for x in DT.finditer(t)))


def scan(slot, texts):
    def row(page, kind, evidence, dates):
        return dict(slot=slot, page=page, kind=kind, evidence=evidence, dates=dates)

    for i, t in enumerate(texts):
        left = (texts[i-1][-250:] if i else "") + " "
        right = " " + (texts[i+1][:250] if i+1 < len(texts) else "")
        block = left + t + right
        def around(hit, size):
            return block[max(0, len(left)+hit.start()-size):len(left)+hit.end()+size]
        for hit in HIT.finditer(t):
            context = around(hit, 210)
            dates = date_text(context)
            important = re.search(r"correct|amend|errat|originally|supersed|updat", hit.group(), re.I)
            if dates or important:
                yield row(i+1, "word", hit.group(), dates)
        for hit in TITLE.finditer(t):
            dates = date_text(around(hit, 100))
            if dates:
                yield row(i+1, "title", hit.group(), dates)
        for hit in END.finditer(t + right):
            if hit.start() >= len(t):
                continue
            context = around(hit, 480)
            oil = re.search(r"WTI|West Texas Intermediate|crude oil", context, re.I)
            gas = re.search(r"natural gas|Henry Hub", context, re.I)
            options = re.search(r"options?|implied volatility|confidence interval", context, re.I)
            tags = [s for s, ok in [("oil", oil), ("gas", gas), ("option", options)] if ok]
            yield row(i+1, "window", "_".join(tags) or "unknown", hit.group(1))


def inspect(slot, data, prior):
    sha = hashlib.sha256(data).hexdigest()
    info = dict(sha256=sha, size=len(data), prior="match" if sha == prior else
                "different" if prior else "new")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if not len(doc) or not cover(slot, norm(doc[0].get_text())):
                return dict(info, state="uncertain_title"), []
            texts = [norm(p.get_text()) for p in doc]
            empty = "|".join(str(j+1) for j,t in enumerate(texts) if not t)
            a, b = [doc.metadata[key] or "" for key in ["creationDate", "modDate"]]
            ca, cb = timestamp(a), timestamp(b)
            order = "unknown" if not (ca and cb and ca.tzinfo and cb.tzinfo) else (
                "conflict" if cb < ca else "ok")
            info.update(state="document", pages=len(texts), empty=empty,
                        created=a, modified=b, order=order,
                        reviewed=sum(len(HIT.findall(t)) for t in texts))
            return info, list(scan(slot, texts))
    except (RuntimeError, ValueError, pymupdf.FileDataError):
        return dict(info, state="unreadable"), []


def output(path, fields):
    file = Path(path)
    first = not file.exists()
    fp = file.open("a")
    writer = csv.DictWriter(fp, fieldnames=fields, lineterminator="\n")
    if first:
        writer.writeheader()
    return fp, writer


def download(slot, session, log, prior):
    for url in names(slot):
        info = dict(slot=slot, source=url)
        for attempt in (1, 2):
            time.sleep(0.7 if attempt == 1 else 4)
            rsp = None
            try:
                rsp = session.get(url, allow_redirects=False, timeout=25)
                code = rsp.status_code
            except requests.exceptions.SSLError:
                code = "TLS"
            except requests.RequestException:
                code = "network"
            log.writerow(dict(slot=slot, url=url, attempt=attempt, http=code))
            if code in {401,403,429,"TLS"}:
                return dict(info, state="denied"), []
            if code in {404,410}:
                break
            if code == 200 and rsp.content.startswith(b"%PDF"):
                doc, ev = inspect(slot, rsp.content, prior)
                return {**info, **doc}, ev
            if code != "network" and code < 500 or attempt == 2:
                return dict(info, state="technical"), []
    return dict(info, state="missing"), []


def main():
    if hashlib.sha1(b"blob " + str(len(Path("CARD.md").read_bytes())).encode() +
                    b"\0" + Path("CARD.md").read_bytes()).hexdigest() != "b01180f4a854e69bd9d324c7684810e399209561":
        raise RuntimeError("Card changed")
    known = dict(PRE.findall(Path("../REVIEW540.md").read_text()))
    assert len(known) == 7
    prior_rows = list(csv.DictReader(Path("documents.csv").open())) if Path("documents.csv").exists() else []
    done = {r["slot"] for r in prior_rows}
    stop = any(r["state"] == "denied" for r in prior_rows)
    df, dw = output("documents.csv", DOC)
    lf, lw = output("requests.csv", LOG)
    ef, ew = output("candidates.csv", EV)
    with df, lf, ef, requests.Session() as session:
        for y in range(2014, 2020):
            for m in range(1, 13):
                slot = f"{y}-{m:02}"
                if slot in done:
                    continue
                if stop:
                    dw.writerow(dict(slot=slot, state="unverified"))
                    continue
                key = next(names(slot)).split("/")[-1]
                row, events = download(slot, session, lw, known.get(key))
                stop = row["state"] == "denied"
                dw.writerow(row)
                ew.writerows(events)
                for fp in (df, lf, ef):
                    fp.flush()
                print(slot, row["state"], len(events), flush=True)


if __name__ == "__main__":
    main()
