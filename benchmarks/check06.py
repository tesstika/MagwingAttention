"""Audit fixture coverage and regressions without running GPU work."""
import argparse
import json
from pathlib import Path


def read(path):
    # A running fixture process may end its current disk buffer mid-record.
    lines=path.read_text(encoding='utf-8-sig').splitlines()
    if lines and not lines[-1].endswith('}'):
        lines.pop()
    return [json.loads(line) for line in lines]


def main(folder,partial):
    result={}
    for label in ('standard','tau0','tau2','tau4','tau8'):
        for name in ('dense','int8','int8fp8'):
            path=folder/((label+'-' if label!='standard' else '')+name+'.jsonl')
            expected=14940 if name=='dense' else 15960
            if partial and not path.exists(): continue
            data=read(path)
            old=read(folder.parent/'Phase3-Attn051'/(name+'.jsonl'))
            if not partial: assert len(data)==expected,(path,len(data),expected)
            assert len(data)<=expected
            old=old[:len(data)]
            assert all(all(a[k]==b[k] for k in ('shape','dtype','mode','layout','seed','algorithm')) for a,b in zip(data,old))
            row=dict(fixtures=len(data),expected=expected,passed=sum(x['passed'] for x in data),
                     new_failures=sum(a['passed'] and not b['passed'] for a,b in zip(old,data)),
                     recoveries=sum(not a['passed'] and b['passed'] for a,b in zip(old,data)),
                     safety_failures=sum(not all(x['checks']) for x in data),
                     changed={k:sum(a[k]!=b[k] for a,b in zip(old,data)) for k in ('head','row','checks','passed','workspace')})
            if label=='standard': assert not any(row['changed'].values())
            assert row['safety_failures']==0,(path,row)
            result[label+'/'+name]=row
            print(label,name,row,flush=True)
    if not partial:
        assert len(result)==15
        (folder/'fixture-audit.json').write_text(json.dumps(result,indent=2),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);parser.add_argument('--partial',action='store_true')
    args=parser.parse_args();main(args.folder,args.partial)
