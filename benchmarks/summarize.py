"""Reduce JSONL timing files in order, keeping the first accepted attempt per pair."""
import collections
import json
import random
import statistics as st
import sys


def dist(vals):
    v = sorted(vals)
    def pct(p):
        x = p*(len(v)-1)
        i = int(x)
        return v[i]+(x-i)*(v[min(i+1,len(v)-1)]-v[i])
    return dict(n=len(v),minimum=v[0],p25=pct(.25),median=pct(.5),p75=pct(.75),
                p95=pct(.95),maximum=v[-1])


def summarize(paths):
    rows = collections.defaultdict(dict)
    controls = {}
    rejected = collections.Counter()
    for path in paths:
        with open(path,encoding="utf-8-sig") as file:
            for line in file:
                record = json.loads(line)
                if "shape" not in record:
                    continue
                key = tuple(record["shape"])
                if "auto" in record:
                    controls.setdefault(key,record)
                elif record["rejected"]:
                    rejected[tuple(record["rejected"])] += 1
                else:
                    rows[key].setdefault(record["index"],record)
    rng = random.Random(2026)
    result = []
    for key,control in controls.items():
        good = list(rows[key].values())
        if not good:
            result.append(dict(shape=key,n=0))
            continue
        def values(arm,metric="us"):
            return [r[arm][metric] for r in good]
        a,b = values("A"),values("B")
        deltas = [x-y for x,y in zip(a,b)]
        med = st.median
        floor = 1.4826*med(abs(x-med(a)) for x in a)
        bootstrap = sorted(med(rng.choices(deltas,k=len(deltas))) for _ in range(10000))
        stats = {arm:{metric:dist(values(arm,metric)) for metric in
                      ("us","wall","enqueue","sm","temp","watts","allocated","reserved")}
                 for arm in "AB"}
        samples = [s for r in good for arm in "AB" for s in r[arm]["samples"]]
        telemetry = {name:dist([s[name] for s in samples]) for name in
                     ("sm","memory","used","local","budget","shared","shared_budget",
                      "external","watts","temp","util","mem_util")}
        telemetry["masks"] = dict(collections.Counter(s["mask"] for s in samples))
        result.append(dict(shape=key,n=len(good),ab=sum(r["order"]=="AB" for r in good),
                           core=control["core"]["us"],native_host=control["core"]["enqueue"],
                           auto=control["auto"]["us"],plan=control["plan_us"],stats=stats,
                           ratio=med(b)/med(a),delta=med(deltas),wins=sum(x>0 for x in deltas),
                           noise=floor,ci=[bootstrap[250],bootstrap[9749]],telemetry=telemetry,
                           significant_win=len(good)==16 and bootstrap[250]>0 and
                           med(deltas)>max(2*floor,.01*med(a))))
    return dict(results=result,rejected={",".join(k):v for k,v in rejected.items()})


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1:]),indent=2))
