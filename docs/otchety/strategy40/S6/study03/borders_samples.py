"""One three-pair test. Only already signed small artificial projections."""
from io import BytesIO
from publish_s603 import (ROLES,HERE,TEMP,require,versions,sha,journal,pack,read,location,
                         parse_entry,checked_bytes,select,directory_sync,room,GIB,pd)
from measure_s603 import artificial,WAVES
from borders_s603 import examples,events,concentration,agree

LIMIT=1024**2
COLUMNS="source_id den ALL BOUNCE BASE C EQ F U C46 j first_q first_z q_side z_side max_share quarter".split()


def signed(root,files,daily):
    prefix=location(files,"ALL","prefix")
    def columns(name,which):
        return pd.read_parquet(BytesIO(read(root,files,name)),columns=which)
    f=columns("review/rights.parquet",COLUMNS)
    z=columns(prefix,["source_id","trace"])
    return dict(paths=events(f,z),days=concentration(daily[["i","t","d","net","xs"]]))


def pins():
    base=versions()
    return dict(baseline=sha(pack(base)),files={p:sha(checked_bytes(HERE/p)) for p in
           ("borders_s603.py","borders_samples.py","synthetic01.jsonl")})


def sample():
    with (HERE/"borders_samples02.jsonl").open("xb") as stream:
        emit=journal(stream)
        before=pins()
        emit("START",code=before,calls=0,limit=LIMIT)
        try:
            directory_sync(HERE)
            require(room(TEMP)>2*GIB+LIMIT,"room")
            examples()
            emit("EXAMPLES",negative=5)
            for label in ("cash_02","oracle_02","matrix_02"):
                emit("FIXTURE",label=label)
                root=TEMP/("S603_"+label)
                raw=checked_bytes(root/"wave.jsonl")
                require(sha(raw)==WAVES[label],"fixture")
                inputs=list(map(parse_entry,raw.splitlines()))
                outputs=[]
                cases=artificial(label)
                require(len(cases)==len(ROLES)==2,"role count")
                for frames,role in zip(cases,ROLES):
                    entry,=[e for e in inputs if e["event"]=="PUBLISHED" and e["role"]==role]
                    data=signed(root/role,select(entry["inventory"]),frames["D"])
                    outputs.append(data)
                err=agree(*outputs)
                sizes=[len(pack(item)) for item in outputs]
                require(max(sizes)<LIMIT-65536,"budget")
                emit("MATCH",label=label,size=sizes,amounts=len(data["days"]),counts=len(data["paths"]),
                     max_abs=err,pins=[sha(pack(item)) for item in outputs])
            require(before==pins() and stream.tell()<LIMIT-4096,"source or budget")
            emit("PASS",calls=0)
        except BaseException as e:
            emit("ERROR",error=repr(e)[:250],calls=0)
            raise


if __name__=="__main__":
    sample()
