"""Offline research decision table. Never modifies kernel dispatch."""
import argparse
from collections import Counter
import hashlib
import itertools
import random
import json
from pathlib import Path
from summarize import summarize


def expected_cases():
    lengths=[(n,n) for n in (1,63,64,65,77,127,154,255,256,512,1024,4095,4096,4097,8192)]
    lengths+=list(itertools.product((256,1024,4096),(1,77,154,231)))+[(65,129)]
    modes="normal correlated repeated zeros offset channel ties peaked smallscale".split()
    for d,layout,dt,seed in itertools.product((64,80,96,128,160),("BLHD","BHLD"),
                                               ("torch.float16","torch.bfloat16"),(42,1337,2026)):
        for (n,m),mode in itertools.product(lengths,modes):
            yield (1,1,n,m,d),layout,dt,mode,seed
        for b,h in itertools.product((1,2),(1,8,10,20,24)):
            yield (b,h,65,129,d),layout,dt,"normal",seed
        for h,n in [(20,1024),(10,4096)]:
            for m in (77,n):
                yield (2,h,n,m,d),layout,dt,"normal",seed


def decisions(args):
    with args.grid.open(encoding="utf-8-sig") as file:
        grid=[json.loads(line) for line in file]
    # Each seed also exercises B=H=1 in the 65x129 batch expansion.
    keys=Counter((tuple(x["shape"]),x["layout"],x["dtype"],x["mode"],x["seed"]) for x in grid)
    complete=keys==Counter(expected_cases())
    numerical=complete and all(
        x.get("algorithm")==2 and x["passed"] and not x["bad_heads"] and all(x["checks"])
        and x["head"][0]<=.15 and x["head"][1]<=.05 and x["head"][2]>=.9985
        for x in grid)
    hardware=None
    for log in args.timing:
        with log.open(encoding="utf-8-sig") as file:
            header=json.loads(next(file))
            signature={k:header[k] for k in ("device","sm","driver","torch","torch_git","cuda",
                                              "dtype","layout","warm","prime","timed","comparison")}
            if signature["comparison"]!="flash-e4m3" or (hardware and hardware!=signature):
                raise ValueError("use only matching Flash versus E4M3 runs")
            if (signature["warm"]<300 or signature["prime"]!=10 or signature["timed"]!=200 or
                    signature["layout"]!="BLHD" or signature["dtype"]!="float16" or
                    signature["sm"]!=[8,9] or header["seed"]!=2026):
                raise ValueError("unexpected execution protocol")
            hardware=signature
            for line in file:
                record=json.loads(line)
                if record["comparison"]!=signature["comparison"]:
                    raise ValueError("mixed comparisons")
                if "index" in record:
                    schedule=["AB","BA"]*8
                    random.Random(2026+sum(record["shape"])).shuffle(schedule)
                    i=record["index"]
                    if not 0<=i<16 or record["order"]!=schedule[i]:
                        raise ValueError("invalid paired order")
    rows=[]
    for r in summarize(args.timing)["results"]:
        b,h,n,m,d=r["shape"]
        timing=(r["n"]==16 and r["ab"]==8 and r["wins"]>=13 and r["ratio"]<=.9 and
                r["significant_win"] and r["ci"][0]>0)
        candidate=numerical and timing and min(n,m)>=1024
        rows.append(dict(shape=r["shape"],accepted=r["n"],wins=r.get("wins"),
                         ratio=r.get("ratio"),ci_us=r.get("ci"),timing=timing,accepted_ab=r.get('ab',0),
                         eligible_for_model_test=candidate,route="stock"))
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.dll,args.adapter)}
    return dict(hardware=hardware,sha256=hashes,algorithm=2,graph=False,numerical=numerical,
                grid_complete=complete,default="stock",cells=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("grid",type=Path)
    parser.add_argument("dll",type=Path)
    parser.add_argument("adapter",type=Path)
    parser.add_argument("timing",nargs="+",type=Path)
    print(json.dumps(decisions(parser.parse_args()),indent=2))
