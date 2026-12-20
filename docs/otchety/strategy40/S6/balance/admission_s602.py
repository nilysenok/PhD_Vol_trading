"""One signed role or one comparison. No branching to other versions on failure."""
from pathlib import Path
import os
import re
import sys
import time
from execute_s602 import (HERE,TEMP,COORD,ROLES,require,sha,checked_bytes,parse_entry,signed,
                        packed,receipt,publish,compare_pair,journal,room,CAP)
from envelope import PROJECT

ACT=COORD/"S602_RELEASE.md"
SHA=r"[0-9a-f]{64}"
REL="data/run/strategy40/S6/"


def counts(raw):
    rows=re.findall(rb"^S5=([0-9]+) S6=([0-9]+) N=([0-9]+)$",raw,re.M)
    require(len(rows)==1,"queue record")
    a,b,n=map(int,rows[0])
    require(a==9499 and b==11109 and a+b==n,"counter mismatch")
    return dict(S5=a,S6=b,N=n)


def request(role,attempt,proof_sha,act_sha,initial,previous=None):
    require(role in ROLES and re.fullmatch("[0-9]{2}",attempt) and attempt=="01","authorization scope")
    require(re.fullmatch(SHA,act_sha) and re.fullmatch(SHA,proof_sha),"SHA")
    require(set(initial)=={"S5","S6","N"} and all(type(i) is int for i in initial.values()) and
            initial["N"]==initial["S5"]+initial["S6"] and initial["S6"]==11109 and
            initial["S5"]==9499,"counter base")
    before=initial.copy()
    if role=="author":
        require(previous is None,"author order")
    else:
        require(type(previous) is str and re.fullmatch(SHA,previous),"missing author pin")
        before["N"]+=12
        before["S6"]+=12
    return dict(round="S6-02:v1",decision="GO",role=role,attempt=attempt,calls=12,
                out=REL+f"S602_{role}_{attempt}",cutoff="2021-12-30",before=before,
                proof_sha256=proof_sha,release_sha256=act_sha,author_run_sha256=previous,
                limit=CAP,reserve=CAP)


def pair_request(attempt,proof_sha,act_sha,initial,runs):
    require(set(runs)==set(ROLES) and all(re.fullmatch(SHA,d) for d in runs.values())
            and len(set(runs.values()))==2,"pair pins")
    spec=request("independent",attempt,proof_sha,act_sha,initial,runs["author"])
    before=spec["before"].copy()
    before["N"]+=12
    before["S6"]+=12
    return dict(round="S6-02:v1",decision="GO",role="pair",attempt=attempt,calls=0,
                out=f"docs/otchety/strategy40/S6/balance/pair_s602_{attempt}.jsonl",cutoff="2021-12-30",
                proof_sha256=proof_sha,release_sha256=act_sha,before=before,runs=runs)


def approval(raw,expected):
    require(packed(parse_entry(raw))==packed(expected),"wrong authorization")
    return sha(raw)


def checked_proof(proof):
    from check_s602 import verify
    require(proof.parent==HERE and re.fullmatch(r"check_s602_[0-9]{2}[.]jsonl",proof.name),"scope")
    return verify(proof)


def token(role,number,proof,previous=None):
    require(role in ROLES and re.fullmatch("[0-9]{2}",number),"approval path")
    act=checked_bytes(ACT)
    spec=request(role,number,sha(checked_bytes(proof)),sha(act),counts(act),previous)
    go=COORD/f"S602_{role}_{number}.json"
    return dict(synthetic=False,role=role,approval=spec,go=approval(checked_bytes(go),spec),proof=proof.name)


def prior(number,proof):
    grant=token("author",number,proof)
    out=PROJECT/grant["approval"]["out"]
    return receipt(out,"author","R",grant)[0]


def prepare(role,number,proof):
    require(role in ROLES and re.fullmatch("[0-9]{2}",number) and number!="00","scope")
    digest=checked_proof(proof)
    if role=="author":
        require(not os.path.lexists(TEMP/f"S602_independent_{number}"),"inverted order")
    previous=prior(number,proof) if role=="independent" else None
    grant=token(role,number,proof,previous)
    out=PROJECT/grant["approval"]["out"]
    require(grant["approval"]["proof_sha256"]==digest and out.parent==TEMP and out.resolve()==out
            and not os.path.lexists(out),"reused run or stale proof")
    return out,grant


def recheck(root,grant):
    role=grant["role"]
    spec=grant["approval"]
    number=spec["attempt"]
    proof=HERE/grant["proof"]
    require(root==PROJECT/spec["out"]/role and root.parent.parent==TEMP and root.resolve()==root
            and proof.parent==HERE and re.fullmatch(r"check_s602_[0-9]{2}[.]jsonl",proof.name),"run path")
    previous=prior(number,proof) if role=="independent" else None
    require(packed(token(role,number,proof,previous))==packed(grant),"permission drift")
    from check_s602 import context
    freeze=parse_entry(signed(proof,spec["proof_sha256"]).splitlines()[0])["freeze"]
    require(freeze==context(),"source changed")


def pair_permit(number,proof):
    digest=checked_proof(proof)
    acts=checked_bytes(ACT)
    dirs,runs={},{}
    for role in ROLES:
        grant=token(role,number,proof,runs.get("author"))
        out=PROJECT/grant["approval"]["out"]
        pin=receipt(out,role,"R",grant)[0]
        dirs[role]=(out,grant,pin)
        runs[role]=pin
    spec=pair_request(number,digest,sha(acts),counts(acts),runs)
    go=approval(checked_bytes(COORD/f"S602_pair_{number}.json"),spec)
    return spec,go,dirs


def compare(number,proof):
    spec,go,dirs=pair_permit(number,proof)
    target=PROJECT/spec["out"]
    require(target.parent==HERE and room(TEMP)>=CAP+1024**2,"pair path or reserve")
    start=time.monotonic()
    with target.open("xb") as f:
        emit=journal(f)
        emit("START",spec=spec,go=go,calls=0)
        try:
            compare_pair("R",dirs,emit)
            require((spec,go,dirs)==pair_permit(number,proof),"pair authority drift")
            emit("PASS",elapsed=time.monotonic()-start)
        except BaseException as exc:
            emit("ERROR",message=repr(exc))
            raise
    print(sha(checked_bytes(target)))


if __name__=="__main__":
    role,number,arg=sys.argv[1:]
    proof=Path(arg).absolute()
    if role=="pair":
        compare(number,proof)
    else:
        out,grant=prepare(role,number,proof)
        print(publish(out,"R",role,grant))
