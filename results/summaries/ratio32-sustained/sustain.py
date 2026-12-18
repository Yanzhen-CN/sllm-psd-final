from types import SimpleNamespace
from statistics import mean

XP,DS="xpress_r4","dspark_b7"

def loop(group,keys,case,run,replace,now,warm=8,period=10):
    stop=warm+3*period
    rows=[]
    terminal=[]
    while now()<stop:
        ready=now()
        admissions=[]
        for key in terminal:
            if now()>=stop:break
            admissions.extend(replace(key))
        if admissions:
            rows[-1]["admissions_after"]=admissions
        t=now()
        if t>=stop:
            break
        ds=group=="ordinary" and (case=="ds" or case=="switch" and warm+period<=t<warm+2*period)
        mode=DS if ds else XP
        task=SimpleNamespace(id=len(rows),group=group,requests=keys,mode=mode,phase="propose")
        proposal=run(task)
        mid=now()
        task.phase="verify"
        result=run(task)
        end=now()
        v=result["verification"]
        assert v["batch"]==len(keys) and set(result["progress"])==set(keys)
        assert result["execution_stream"]==proposal["execution_stream"]
        parts=v.get("groups",[v])
        rows.append(dict(start=t,mid=mid,end=end,refill=t-ready,replaced=len(terminal),
                         mode=mode,batch=len(keys),stream=result["execution_stream"],
                         progress=result["progress"],calls=len(parts),
                         queries=sum(p["query_width"]*p["batch"] for p in parts),
                         terminal=result["terminal"]))
        terminal=result["terminal"]
    return rows

def validate(ch,h,case,warm=8,period=10):
    assert len({r[0]["stream"] for r in ch.values()})==2
    summary={}
    for g,size in [("protected",h),("ordinary",32-h)]:
        rows=ch[g]
        assert all(r["batch"]==size and r["start"]<r["end"] for r in rows)
        assert all(b["replaced"]==len(a["terminal"]) for a,b in zip(rows,rows[1:]))
        modes=[r["mode"] for i,r in enumerate(rows) if i==0 or r["mode"]!=rows[i-1]["mode"]]
        assert modes==([XP] if g=="protected" or case=="xp" else [DS] if case=="ds" else [XP,DS,XP])
        windows=[]
        for i in range(3):
            a=warm+i*period
            completed=[r for r in rows if a<=r["end"]<a+period]
            assert completed and sum(sum(r["progress"].values()) for r in completed)>0
            decode=sum(sum(r["progress"].values()) for r in completed)
            inserts=[v for r in rows for v in r.get("admissions_after",[]) if a<=v["end"]<a+period]
            bootstrap=sum(v["tokens"] for v in inserts)
            windows.append(dict(tps=(decode+bootstrap)/period,decode_tps=decode/period,
                             bootstrap_tokens=bootstrap,admissions=len(inserts),
                             blocks=len(completed),refill_ms=1000*sum(max(0,min(a+period,v["end"])-max(a,v["start"])) for r in rows for v in r.get("admissions_after",[])),
                             ds_seconds=sum(max(0,min(a+period,r["end"])-max(a,r["start"])) for r in rows if r["mode"]==DS)))
        summary[g]=dict(windows=windows,tps=mean(w["tps"] for w in windows),
                        changes=[b["start"]-warm for a,b in zip(rows,rows[1:]) if a["mode"]!=b["mode"]])
    return summary
