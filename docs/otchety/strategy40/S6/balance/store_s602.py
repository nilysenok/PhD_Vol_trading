"""Role-local durable publication for the synthetic S6-02 scenarios only."""
import csv
import io
import os
import uuid
from source_s602 import ARM,IDS,Callbacks
from fixture_s602 import MODES, generated,fingerprints
from envelope import TEMP,ROLES,require,sha
from rupture import strict_clone
from c104_artifacts import (canonical, safe_component, verify, tree_inventory, lifecycle_attempts)
from c104_registry import HEADER
from c131_budget import Budget, checked_bytes, parse_entry
from c131_storage import Writer
from c131_stage import Publication,VIEWS,SCORES,STANDARD_FACTS,packed,goals,standard_facts
from c131_integration import read,table

LIMIT=256*1024**2



def account(starts,scope):
    buf=io.StringIO(newline="")
    writer=csv.writer(buf)
    writer.writerow(HEADER)
    for i,rec in enumerate(starts,1):
        memo=rec["name"]+"; START; synthetic S6-02 "+scope
        for key in ("attempt_id","run_id","provenance_sha256","inputs"):
            memo+="; "+key+"="+rec[key]
        writer.writerow([i,memo,*[""]*6])
    return buf.getvalue().encode()


def view_ids(p):
    return set(VIEWS) if p=="CTRL" else {"primary"}


class Session(Publication):
    def __init__(self,budget,role,scenario,pins):
        require(role in ROLES and scenario in MODES and budget.root.name==role
                and TEMP in budget.root.parents,"synthetic role")
        self.b,self.role,self.kind=budget,role,scenario
        self.root=budget.root/"selected"
        self.meta=dict(synthetic=True,version="S6-02:v1",ids=IDS,role=role,kind=scenario,
                       target_csv=goals(),code=pins)
        self.h=sha(canonical(self.meta).encode())
        self.uid=uuid.uuid4().hex
        self.boot=budget.root/"boot.jsonl"
        self.logpath=self.root/"lifecycle.jsonl"
        self.registry=budget.root/"attempts.csv"
        self.prefix,self.starts,self.results={},[],{}
        self.pending=None
        self.failed=self.closed=self.sealed=False
        try:
            self.log("START",boot=True,attempt_id="BOOT",name="BOOT")
            budget.mkdir(self.root)
            self.writer=Writer(self.root,budget,clone=strict_clone)
            budget.write(self.root/"provenance.json",packed(dict(run_id=self.uid,
                         provenance_sha256=self.h,provenance=self.meta)))
            self.log("RUN_START",name="run")
        except BaseException as e:
            self.aborted(e)
            raise

    def sources(self,views,descriptors,evidence):
        folder=self.root/"source"
        self.b.mkdir(folder)
        files={}
        for name in ("original_raw","normalized_raw","original_dividends","normalized_dividends"):
            frame=views[3][name]
            files[name]=self.writer.write(frame,folder/(name+".parquet"))
        for name in ("index_bars","index_days","rate_base_nominal","rate_adjusted_nominal",
                     "rate_base_calendar","rate_adjusted_calendar"):
            frame=views[3][name].to_frame("value").reset_index()
            files[name]=self.writer.write(frame,folder/(name+".parquet"))
        self.bound=self.b.write(self.root/"inputs.json",packed(dict(run_id=self.uid,role=self.role,
                files=files,descriptors=descriptors,evidence=evidence)))

    def guard(self):
        for path,h in self.prefix.items():
            read(path,h)
        require(checked_bytes(self.registry)==account(self.starts,self.kind),"account prefix")
        require(checked_bytes(self.root/"provenance.json")==packed(dict(run_id=self.uid,
                provenance_sha256=self.h,provenance=self.meta)),"provenance")
        read(self.root/"inputs.json",self.bound)
        for start in self.starts:
            item=self.root/("id_"+start["name"].encode().hex()+"_"+start["attempt_id"])
            require(checked_bytes(item/"START.json")==packed(start),"start prefix")
        successes={}
        for e in map(parse_entry,checked_bytes(self.logpath).splitlines()):
            if e["status"]=="SUCCESS":
                m=parse_entry(read(self.root/e["manifest"],e["manifest_sha256"]))
                successes[e["name"]]={k:v["metrics"] for k,v in m["views"].items()}
        require(canonical(successes)==canonical(self.results),"previous results")
        for path in self.writer.known:
            self.writer._prior(path)

    def invoke(self,p,callbacks,emit):
        require(not self.failed and not self.closed and len(self.results)<len(IDS)
                and len(self.starts)==len(self.results) and p==ARM[len(self.results)] and not self.pending,
                "callback sequence")
        token=uuid.uuid4().hex
        name=IDS[ARM.index(p)]
        folder=self.root/("id_"+name.encode().hex()+"_"+token)
        identity=dict(name=name,strategy="S6",attempt_id=token,inputs=self.bound)
        self.pending=identity
        try:
            start=self.log("START",**identity)
            self.starts.append(start)
            self.b.mkdir(folder)
            self.b.write(folder/"START.json",packed(start))
            content=account(self.starts,self.kind)
            prior=b"" if len(self.starts)==1 else account(self.starts[:-1],self.kind)
            require(content.startswith(prior),"CSV prefix")
            self.extend(self.registry,content[len(prior):])
            self.guard()
            emit("CALL",role=self.role,start=start,registry=self.prefix[self.registry])
            value=callbacks.call(p)
            require(set(value["views"])==view_ids(p),"view IDs")
            views={}
            for v,view in value["views"].items():
                tables=dict(view["tables"])
                if p=="CTRL" and v in VIEWS[:3]:
                    tables["positions"]=standard_facts(tables["positions"],view["market"])
                records=self.save_tables(folder/safe_component(v),tables)
                views[v]=dict(artifacts=records,metadata=view["metadata"])
            metrics=callbacks.lib.score_result(value,"S6")
            require(set(metrics)==view_ids(p) and all(SCORES<=m.keys() for m in metrics.values()),"scores")
            for v in views:
                views[v]["metrics"]=metrics[v]
            record=dict(**identity,views=views,run_id=self.uid,provenance_sha256=self.h,
                        metadata=value.get("metadata",{}))
            h=self.b.write(folder/"manifest.json",packed(record))
            self.guard()
            self.log("SUCCESS",**identity,manifest=folder.name+"/manifest.json",manifest_sha256=h)
            self.pending=None
            self.results[name]=metrics
        except BaseException as e:
            self.failed=True
            if not self.b.stopped and self.starts and self.starts[-1]["attempt_id"]==token:
                partial=getattr(e,"s602_partial",getattr(e,"c118_partial",{}))
                if partial:
                    files=self.save_tables(folder/"partial",partial)
                    self.b.write(folder/"partial.json",packed(dict(**identity,artifacts=files)))
                self.failure(e,folder)
            raise

    def finish(self):
        require(not self.closed and not self.failed and tuple(self.results)==IDS and not self.pending,"wave")
        self.guard()
        raw=checked_bytes(self.logpath)
        attempts=lifecycle_attempts(list(map(parse_entry,raw.splitlines())))
        result=self.b.write(self.root/"result.json",packed(self.results))
        completion=dict(lifecycle_prefix_sha256=sha(raw),lifecycle_prefix_size=len(raw),
                        attempts=attempts,inventory=tree_inventory(self.root))
        seal=self.b.write(self.root/"completion.json",packed(completion))
        self.log("RUN_SUCCESS",name="run",result_sha256=result,completion_sha256=seal)
        self.sealed=True
        self.log("SUCCESS",boot=True,attempt_id="BOOT",name="BOOT",completion_sha256=seal)
        self.closed=True

    def aborted(self,error):
        if not self.b.stopped and not self.pending and not self.sealed and self.logpath.exists():
            status="INTERRUPTED" if isinstance(error,(KeyboardInterrupt,SystemExit)) else "ERROR"
            try:
                self.log("RUN_"+status,name="run",not_run=list(IDS[len(self.starts):]))
                self.log(status,boot=True,attempt_id="BOOT",name="BOOT",exception=type(error).__name__)
                self.failed=self.closed=True
                return
            except Exception:
                self.b.stopped=True
        super().aborted(error)


def save(budget,kind,role,pins,emit):
    session=Session(budget,role,kind,pins)
    try:
        views,desc,proof=generated(kind)
        session.sources(views,desc,proof)
        steps=Callbacks(role,views,desc)
        for p in ARM:
            session.invoke(p,steps,emit)
        require(fingerprints(views)==proof["inputs"],"input mutation")
        session.finish()
    except BaseException as e:
        session.aborted(e)
        raise
    return session.bound


def restore(root,kind,role,pins,bound):
    require(kind in MODES and role in ROLES and root.name==role and TEMP in root.parents
            and root.resolve(strict=True)==root and Budget.recover(root) is None,"role scope")
    selected=root/"selected"
    proof=parse_entry(read(selected/"provenance.json"))
    uid,digest=proof["run_id"],proof["provenance_sha256"]
    expected=dict(synthetic=True,version="S6-02:v1",ids=IDS,role=role,kind=kind,target_csv=goals(),code=pins)
    require(canonical(proof["provenance"])==canonical(expected) and sha(canonical(expected).encode())==digest,"metadata")
    sources=parse_entry(read(selected/"inputs.json",bound))
    require(sources["run_id"]==uid and sources["role"]==role,"input binding")
    files=sources["files"]
    require(len(files)==10,"source count")
    for k,item in files.items():
        require(item["path"]=="source/"+safe_component(k)+".parquet","source path")
        read(selected/item["path"],item["sha256"])
    log=list(map(parse_entry,read(selected/"lifecycle.jsonl").splitlines()))
    boot=list(map(parse_entry,read(root/"boot.jsonl").splitlines()))
    require([e["status"] for e in boot]==["START","SUCCESS"] and
            [e["status"] for e in log]==["RUN_START"]+["START","SUCCESS"]*len(IDS)+["RUN_SUCCESS"] and
            log[-1]["completion_sha256"]==boot[1]["completion_sha256"],"journal order")
    require(all(e["role"]==role and e["run_id"]==uid and e["provenance_sha256"]==digest for e in boot+log),"binding")
    require(account(log[1:-1:2],kind)==read(root/"attempts.csv") and
            len({e["attempt_id"] for e in log[1:-1:2]})==len(IDS),"CSV")
    score=parse_entry(read(selected/"result.json",log[-1]["result_sha256"]))
    require(set(score)==set(IDS),"summary IDs")
    result={}
    for p,start,end in zip(ARM,log[1:-1:2],log[2:-1:2]):
        name=IDS[ARM.index(p)]
        token=start["attempt_id"]
        folder="id_"+name.encode().hex()+"_"+token
        require(len(token)==32 and bytes.fromhex(token).hex()==token and
                end["manifest"]==folder+"/manifest.json" and read(selected/folder/"START.json")==packed(start),
                "attempt location")
        m=parse_entry(read(selected/end["manifest"],end["manifest_sha256"]))
        require(all(e["name"]==name and e["attempt_id"]==token and e["inputs"]==bound and e["strategy"]=="S6"
                    and e["run_id"]==uid and e["provenance_sha256"]==digest for e in (start,end,m)),"attempt")
        require(set(m["views"])==view_ids(p),"views")
        items={}
        for v,obj in m["views"].items():
            tables={}
            for k,rc in obj["artifacts"].items():
                require(rc["path"]==folder+"/"+v+"/"+safe_component(k)+".parquet","location")
                tables[k]=table(selected,rc)
            items[v]=dict(tables=tables,metadata=obj["metadata"],metrics=obj["metrics"])
        require(canonical(score[name])==canonical({v:o["metrics"] for v,o in items.items()}),"metric binding")
        result[p]=items
    check=verify(selected)
    require(check["attempts"]==len(IDS) and check["saved_money_views"]==len(IDS)+3 and check["status"]=="PASS","verify")
    return result
