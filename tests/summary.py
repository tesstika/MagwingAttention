import json
import sys

with open(sys.argv[1],encoding="utf-8") as f:
    data = [json.loads(line) for line in f]
for dt in sorted({r["dtype"] for r in data}):
    subset = [r for r in data if r["dtype"] == dt]
    print(dt, "fixtures", len(subset), "heads", sum(r["shape"][0]*r["shape"][1] for r in subset),
          "failures", sum(not r["passed"] for r in subset))
    small = [r["fp64_ref_max"] for r in subset if r["fp64_ref_max"] is not None]
    print("FP64",len(small),max(small))
    for group in ("head","row","flash"):
        for i,op in enumerate((max,max,min)):
            r = op(subset,key=lambda r:r[group][i])
            print(group,i,r[group][i],r["shape"],r["layout"],r["mode"],r["seed"],int(r[group][i+3]))
