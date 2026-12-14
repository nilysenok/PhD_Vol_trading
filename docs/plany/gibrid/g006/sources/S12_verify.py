"""Offline cross-check of the frozen S12 audit. No network calls."""
from collections import Counter
import csv
import hashlib
from pathlib import Path
import re
from urllib.parse import urlparse


def rows(name):
    with open(name,newline="") as fp:
        return list(csv.DictReader(fp))


def main():
    card=Path("S12_CARD.md").read_bytes()
    assert hashlib.sha1(b"blob "+str(len(card)).encode()+b"\x00"+card).hexdigest()=="0daee04729fb93efa6e253a75b9e5a0a6508fbcc"
    slots=[f"{y}-{m}" for y in range(2014,2020) for m in ("02","05","08","11")]
    docs=rows("S12_inventory.csv")
    logs=rows("S12_requests.csv")
    evidence=rows("S12_evidence.csv")
    assert [r["slot"] for r in docs]==slots
    assert len(logs)==1
    assert logs[0]=={"slot":slots[0],"url":docs[0]["url"],"attempt":"1","http":"403"}
    assert docs[0]["outcome"]=="denied"
    assert all(r["outcome"]=="not_checked" and not r["url"] for r in docs[1:])
    assert all(not r["pages"] and not r["sha256"] for r in docs)
    assert Counter(r["scope"] for r in evidence)=={"indexed_extract":4,"title_only":2,"unreadable":1}
    for r in evidence:
        parsed=urlparse(r["url"])
        assert parsed.scheme=="https" and parsed.netloc=="www.bankofengland.co.uk"
        assert not parsed.query and not parsed.fragment
        assert re.fullmatch(r"/-/media/boe/files/(?:inflation-report|monetary-policy-report)/(201[4-9])/(?:[a-z]+/)?[a-z-]+-\1\.pdf",parsed.path)
        if r["scope"]!="unreadable":
            assert 0<int(r["pdf_page"])<=int(r["reported_pages"])
        else:
            assert not r["excerpt"]
    assert len(set(r["url"] for r in evidence if r["scope"]=="indexed_extract"))==3
    print("S12 PASS: 24 slots, 1 HTTP 403, 23 not checked, 0 archived file hashes")
    print("Preliminary evidence: 4 extracts in 3 PDFs, 2 title checks, 1 unresolved URL")


if __name__=="__main__":
    main()
