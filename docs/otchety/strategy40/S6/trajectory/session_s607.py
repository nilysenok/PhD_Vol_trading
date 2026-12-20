"""Role-local publication. Same layout and accounting as store_s607, with explicit R labels."""
import csv
import io
import uuid
from wave_s607 import pins
from load_s607 import limit
from source_s607 import ARM,IDS
from store_s607 import LIMIT,Session,ROLES,TEMP,require,sha,read,parse_entry,view_ids,strict_clone
from quota_s607 import CAP,OTHER,forecast,HERE
from c104_artifacts import canonical,safe_component,verify
from c104_registry import HEADER
from c131_budget import Budget,checked_bytes
from c131_storage import Writer
from c131_stage import VIEWS,SCORES,packed,goals,standard_facts
from c131_integration import table


class Ledger(Budget):
    def __init__(self,root,role,kind):
        require(role in ROLES and root.name==role and root.parent.parent==TEMP and
                kind in ("positive","cash","R"),"role location")
        cap=CAP if kind=="R" else LIMIT
        prefix="S607_"+role+"_" if kind=="R" else "S607_test_"+kind+"_"
        require(root.parent.name.startswith(prefix),"wave path")
        plan=forecast(HERE/"forecast01.jsonl")[ROLES.index(role)]
        super().__init__(root,limit=cap,reserve=cap,pending=OTHER+(cap if role=="author" else 0))
        self.due={e["key"]:e["charge"] if kind=="R" else 0 for e in plan["entries"]}
        self.replan()

    def replan(self):
        self.plan(sum(self.due.values())+12*1024**2)

    def settle(self,p,v,k,rows):
        require(rows<=limit(p,v,k),"too many rows "+k)
        self.due.pop("/".join((p,v,k)))
        self.replan()


class Output(Writer):
    def write(self,frame,path):
        parent=path.parent
        if parent.name=="source":
            self.budget.settle("source","",path.stem,len(frame))
        elif parent.name!="partial":
            name=bytes.fromhex(parent.parent.name.split("_")[1]).decode()
            require(name in IDS,"policy name")
            self.budget.settle(name.split(":")[1],parent.name,path.stem,len(frame))
        return super().write(frame,path)


def provenance(kind,role,grant):
    require(role in ROLES and kind in ("positive","cash","R") and grant["role"]==role
            and grant["synthetic"] is (kind!="R"),"bad scope")
    return dict(synthetic=kind!="R",version="S6-07:v1",ids=IDS,role=role,kind=kind,
                target_csv=goals(),authority=grant)


def account(starts,scope):
    buf=io.StringIO(newline="")
    writer=csv.writer(buf)
    writer.writerow(HEADER)
    for i,rec in enumerate(starts,1):
        memo=rec["name"]+"; START; S6-07:v1 "+scope
        for key in ("attempt_id","run_id","provenance_sha256","inputs"):
            memo+="; "+key+"="+rec[key]
        writer.writerow([i,memo,*[""]*6])
    return buf.getvalue().encode()


class Publication(Session):
    def __init__(self,budget,role,scenario,grant):
        self.meta=provenance(scenario,role,grant)
        self.b,self.role,self.kind=budget,role,scenario
        self.root=budget.root/"selected"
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
            self.writer=Output(self.root,budget,clone=strict_clone)
            budget.write(self.root/"provenance.json",packed(dict(run_id=self.uid,
                         provenance_sha256=self.h,provenance=self.meta)))
            self.log("RUN_START",name="run")
        except BaseException as e:
            self.aborted(e)
            raise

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
                partial=getattr(e,"s607_partial",getattr(e,"c118_partial",{}))
                if partial:
                    files=self.save_tables(folder/"partial",partial)
                    self.b.write(folder/"partial.json",packed(dict(**identity,artifacts=files)))
                self.failure(e,folder)
            raise


def restore(root,kind,role,grant,bound):
    require(kind in ("cash","positive","R") and role in ROLES and root.name==role and TEMP in root.parents
            and root.resolve(strict=True)==root and Budget.recover(root) is None,"role scope")
    selected=root/"selected"
    proof=parse_entry(read(selected/"provenance.json"))
    uid,digest=proof["run_id"],proof["provenance_sha256"]
    expected=provenance(kind,role,grant)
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
            len({e["attempt_id"] for e in log[1:-1:2]}  )==len(IDS),"CSV")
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
