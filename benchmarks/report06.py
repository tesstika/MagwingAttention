"""Summarize every v0.6 record; keep flagged timing pairs visible."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import subprocess


def load(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]


def p95(values):
    return sorted(values)[max(0,(95*len(values)+99)//100-1)]


def main(folder,report,root):
    revision=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True).strip()
    text=['# MagwingAttention v0.6 — lazy rescaling and clean-room block sparse','',
          f'31 December 2026 · RTX 4080 SM89 · local source `{revision}` ({"working tree edits" if dirty else "clean commit"}); no push.','',
          '## Decision','',
          'Keep standard online rescaling (`MW_LAZY_TAU=-1`) as the release default. '
          'The tau sweep is experimental: positive thresholds change rounded probabilities, '
          'and the per-row trial spills in one signed D128 specialization. '
          'No lazy candidate is promoted merely for an algebraic identity or an isolated timing win. '
          'The sparse path is additive and opt-in for real, explicit model masks; it does not authorize approximate pruning.','',
          '## Provenance and scope','',
          'Implementation derives from MagwingAttention v0.5.1 (`5641bc5`) and first-principles online softmax. '
          'No file below `D:\\Programming\\Magwing\\openSourceProjects` was opened or inspected. '
          'Protected environments, models and applications were not modified. '
          'The locked `BenchApps/sage_bench/.venv` interpreter was used read-only with `-B`. '
          'CUDA warp-vote semantics and Torch stable registration / graph lifetime were checked against vendor documentation.','',
          'Raw records, build logs, imports, resource listings and failed exploratory attempts are retained in '
          '[Phase3-Attn06](../Benchmarks/Phase3-Attn06/). Reproduce with `tests/build06.ps1`, '
          '`tests/phase06.py`, the original `tests/grid.py`, and `benchmarks/report06.py`.','',
          '## Build, ABI and binary hygiene','',
          '| Target | Kernels | Maximum registers | Stack/local bytes | Spill verdict | Hardware |',
          '|---|---:|---:|---:|---|---|']
    resources=(folder/'multi.res').read_text(encoding='utf-8-sig')
    targets={}
    for section in resources.split('arch = sm_')[1:]:
        sm=section.splitlines()[0].strip()
        rows=re.findall(r'REG:(\d+) STACK:(\d+).*?LOCAL:(\d+)',section)
        values=targets.setdefault(sm,[])
        values.extend(tuple(map(int,x)) for x in rows)
    assert set(targets)=={'80','86','89','120'}
    for sm,rows in sorted(targets.items(),key=lambda x:int(x[0])):
        assert all(stack==local==0 for _,stack,local in rows)
        text.append(f'| SM {sm} | {len(rows)} | {max(r[0] for r in rows)} | 0 / 0 | PASS | '+('RTX 4080' if sm=='89' else 'Compile only')+' |')
    text+=['','| Experimental SM89 build | ptxas entries | Maximum registers | Maximum spill stores / loads per kernel |',
           '|---|---:|---:|---:|']
    for label in ('tau0','tau2','tau4','tau8','row0'):
        build=(folder/f'build-{label}.log').read_text(encoding='utf-8-sig')
        regs=[int(x) for x in re.findall(r'Used (\d+) registers',build)]
        spills=[tuple(map(int,x)) for x in re.findall(r'(\d+) bytes spill stores, (\d+) bytes spill loads',build)]
        assert regs and spills
        stores=max(x[0] for x in spills); loads=max(x[1] for x in spills)
        if label!='row0': assert stores==loads==0
        text.append(f'| {label} | {len(regs)} | {max(regs)} | {stores} / {loads} |')
    text+=['','The shipping multi-target build has zero stack/local storage, with ptxas reporting zero spill loads/stores. '
           'Targets are native CUBINs, not a hardware validation claim for Ampere or SM120. '
           'The experimental per-row tau0 binary has 4-byte spill stores and loads in the D128 M3 tail specialization and is rejected. '
           'Other experimental builds are not shipping defaults.','',
           'Frozen ABI: `mw_desc_v1` remains 240 bytes, alignment 8; `mw_abi_version()` remains 0x00010000. '
           'Exports 1–8 are unchanged. Sparse create/forward/destroy are additive ordinals 9/10/11 with a separate 320-byte descriptor. '
           '`pe.txt` verifies the core imports only KERNEL32.dll; the optional bridge imports python3.dll, stable Torch C functions and system CRT. '
           '`native.txt` records all three native C/C++/lifetime tests passing; `resources.txt` checks SM89 instruction/resource invariants.','']
    text+=['| Contract check | Verified result | Evidence |','|---|---|---|',
           '| Toolchain | nvcc 13.5.79; MSVC 19.53.36919; C++17 core, C++20 stable bridge | build.log, build-multi.log |',
           '| Frozen descriptor | 240 bytes, alignment 8; abi_major=1; mw_abi_version=0x00010000 | native C/C++ assertions, Python ctypes assertions |',
           '| Original exports | ordinals 1–8 unchanged | pe.txt |',
           '| Additive sparse ABI | separate 320-byte descriptor, alignment 8; exports 9–11 | native C/C++ assertions, pe.txt |',
           '| Core direct imports | KERNEL32.dll only | pe.txt |',
           '| Optional bridge | python3.dll, torch_cpu.dll stable C API (68 imports), system CRT/KERNEL32 only | pe.txt |',
           '| Native and lifetime tests | 3 / 3 pass | native.txt |',
           '| Existing adapter graphs | 56 cases × 1,000 replays pass | adapter.log |',
           '| Shared-stage/zero/extremal tests | 40 combinations × 100 repeats pass | staging.log |',
           '| Independent quantized recurrence | 40 comparisons pass original tolerances | int8-math.log |','']
    binaries=[root/'build051/magwing_attn.dll',root/'build06/magwing_attn.dll',root/'build06-multi/magwing_attn.dll',root/'build06/_magwing_attn_torch.pyd']
    binaries += [root/f'build06-{label}/magwing_attn.dll' for label in ('tau0','tau2','tau4','tau8','row0')]
    hashes={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in binaries}
    recorded=load(folder.parent/'Phase3-Attn051/run.jsonl')[0]['sha256']['magwing_attn.dll']
    assert hashes['build051/magwing_attn.dll']==recorded
    text += ['The frozen baseline DLL SHA256 matches the v0.5.1 benchmark receipt. All tested binary hashes are in hashes.json.','']
    (folder/'hashes.json').write_text(json.dumps(hashes,indent=2),encoding='utf8')
    grid={}
    for name in ('dense','int8','int8fp8'):
        file=folder/(name+'.jsonl')
        if not file.exists(): continue
        data=load(file); old=load(folder.parent/'Phase3-Attn051'/(name+'.jsonl'))
        expected=14940 if name=='dense' else 15960
        assert len(data)==len(old)==expected,(name,len(data))
        keys=('shape','dtype','mode','layout','seed','algorithm')
        assert all(all(a[k]==b[k] for k in keys) for a,b in zip(data,old))
        delta={k:sum(a[k]!=b[k] for a,b in zip(data,old)) for k in ('head','row','checks','passed','bad_heads')}
        grid[name]=dict(fixtures=len(data),passed=sum(x['passed'] for x in data),
                        nan_or_guard_failures=sum(not all(x['checks']) for x in data),delta=delta)
    (folder/'grid-summary.json').write_text(json.dumps(grid,indent=2),encoding='utf8')
    text+=['## Experiment A: numerical evidence','',
           '| Path | Fixtures | Passed unquantized reference gate | Safety/guard failures | Statistics changed vs v0.5.1 |',
           '|---|---:|---:|---:|---:|']
    for name,v in grid.items():
        text.append(f"| {name} | {v['fixtures']} | {v['passed']} | {v['nan_or_guard_failures']} | {v['delta']} |")
    text+=['','Full legacy fixtures were also run separately for each warp-vote tau build. '
           'A regression below means a baseline-passing fixture newly fails the original unquantized reference gate; '
           'a recovery is the converse. Safety failures include guard, determinism and finite-metric checks.','',
           '| Variant | Path | Fixtures | Passed | New failures vs v0.5.1 | Recoveries | Safety failures | Max head absolute error |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    variant_grid={}
    for label in ('tau0','tau2','tau4','tau8'):
        for name in ('dense','int8','int8fp8'):
            data=load(folder/f'{label}-{name}.jsonl'); old=load(folder.parent/'Phase3-Attn051'/f'{name}.jsonl')
            assert len(data)==len(old)==(14940 if name=='dense' else 15960)
            assert all(all(a[k]==b[k] for k in ('shape','dtype','mode','layout','seed','algorithm')) for a,b in zip(data,old))
            v=dict(fixtures=len(data),passed=sum(x['passed'] for x in data),
                   new_failures=sum(a['passed'] and not b['passed'] for a,b in zip(old,data)),
                   recoveries=sum(not a['passed'] and b['passed'] for a,b in zip(old,data)),
                   safety_failures=sum(not all(x['checks']) for x in data),max_head_error=max(x['head'][0] for x in data))
            variant_grid[f'{label}/{name}']=v
            text.append(f"| {label} | {name} | {len(data)} | {v['passed']} | {v['new_failures']} | {v['recoveries']} | {v['safety_failures']} | {v['max_head_error']:.6g} |")
    (folder/'variant-grid-summary.json').write_text(json.dumps(variant_grid,indent=2),encoding='utf8')
    torture=load(folder/'torture-final.jsonl')
    torture=[x for x in torture if x.get('test')=='torture']
    assert len(torture)==300 and all(x['passed'] for x in torture)
    creep=[x for x in load(folder/'quant-creep.jsonl') if x.get('test')=='quant_creep']
    assert len(creep)==80 and all(x['passed'] for x in creep)
    text+=['','M3/M4 already failed the '
           'unquantized quality gate in v0.5.1 and remain research opt-ins. These failures cannot be described as new zero-regression passes. '
           'All 300 lazy torture records cover tau0/2/4/8 and per-row tau0, FP16/BF16, D64/128, L129/8192/16384, '
           'creeping +0.4 log2 increments, +40 natural-log jumps, cancellation, poisoned NaN/-infinity tail padding and empty query-block prefixes. '
           'M1 output/LSE is compared to masked dense FP32; M3/M4 output is compared separately with the actual quantized baseline. '
           'Dense v1 exposes no LSE tensor; the LSE tests use the shared M1 recurrence through the additive sparse entry point.','',
           '| Variant | Torture cases | Max M1 output error | Max LSE error | Max M3 baseline drift | Max M4 baseline drift |',
           '|---|---:|---:|---:|---:|---:|']
    for label in ('tau0','tau2','tau4','tau8','row0'):
        data=[x for x in torture if x['label']==label]
        drift=lambda alg:max((a['baseline_delta'] for x in data for a in x['delta'] if a['algorithm']==alg),default=0)
        text.append(f"| {label} | {len(data)} | {max(x['error'] for x in data):.6g} | {max(x['lse_error'] for x in data):.6g} | {drift(3):.6g} | {drift(4):.6g} |")
    text+=['',f"An additional {len(creep)} quantized creeping cases use +0.4 base-two units per actual physical tile: "
           '64 keys for D64 M3/M4 and D128 M4, 32 for D128 M3, at L8192/16384 with both input dtypes. '
           'The FP32 reference is computed from the shared query row, with both baseline and candidate errors retained in quant-creep.jsonl.']
    contracts_file=folder/'contracts.jsonl'
    if contracts_file.exists():
        checks=load(contracts_file)
        zeros=Counter(x['algorithm'] for x in checks if x.get('test')=='zero' and x['passed'])
        assert zeros=={1:24,3:24,4:24}
        text+=['','All zero-V outputs below are exact zero with zero NaNs. CSR/alias rejection cases are in the corresponding contracts.jsonl files.','',
               '| Build | M1 zero-V passes | M3 zero-V passes | M4 zero-V passes |','|---|---:|---:|---:|',
               '| Standard | 24 | 24 | 24 |']
        for label in ('tau0','tau2','tau4','tau8'):
            data=load(folder/f'{label}-contracts.jsonl')
            zeros=Counter(x['algorithm'] for x in data if x.get('test')=='zero' and x['passed'])
            assert zeros=={1:24,3:24,4:24}
            text.append(f'| {label} | 24 | 24 | 24 |')
    text+=['','### Exact algebra and finite-precision distinction','',
           'Maintain numerator R and denominator Z in the same exponent reference m_ref. '
           'Defer while the new maximum stays within tau base-two units; otherwise multiply R and Z by exp2(m_ref-m_new) '
           'and commit m_ref=m_new. R/Z and m_ref*ln(2)+ln(Z) are unchanged in real arithmetic. '
           'No separate historical maximum is needed while deferred: it already lies inside the threshold. '
           'The first finite tile always establishes a reference. All logits are finite by contract; poisoned storage beyond logical length is ignored.','',
           'M4 in this repository uses **3.5**, not 448, as the P multiplier because its inner accumulator is FP16. '
           'For positive tau the experiment uses 3.5/2^tau and compensates by 2^tau in the epilogue. '
           'Thus each 32-key partial remains bounded by 32*448*3.5=50,176. '
           'This avoids FP8 saturation and FP16 partial overflow but reduces useful probability resolution; the measured drift is retained.','',
           '## Experiment A: paired timing (microseconds)','',
           'Every cell uses the same fixed BHLD-contiguous tensors and locked Python/Torch/CUDA runtime. Native preallocated calls are captured into '
           'CUDA graphs to isolate device work (M3/M4 include all preparation kernels). Each sample averages 30 replays; '
           'eight alternating AB/BA pairs per candidate are retained. These are batch-mean event latencies, not host API latency. '
           'SM clocks, temperature, power and throttle reasons are stored before/after each arm. No sample is silently dropped.','',
           '| B×H / L / D | dtype | Path | v0.5.1 | τ0 | τ2 | τ4 | τ8 | per-row τ0 | clock flags / pairs |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    lazy=load(folder/'lazy-timing.jsonl')
    environment=next(x for x in lazy if x.get('test')=='environment')
    text[4:4]=[f"Runtime: Torch {environment['torch']}, CUDA {environment['cuda']}, GPU {environment['gpu']}; MSVC 19.53.36919 and nvcc 13.5.79 (build logs).",'']
    groups=defaultdict(list)
    for x in lazy:
        if x.get('test')=='timing': groups[(tuple(x['shape']),x['dtype'],x['algorithm'])].append(x)
    csvrows=[]
    for (shape,dt,alg),data in groups.items():
        controls=[r['results']['control']['us'] for r in data]
        vals={name:median(r['results'][name]['us'] for r in data if r['candidate']==name)
              for name in ('tau0','tau2','tau4','tau8','row0')}
        b,h,n,d=shape
        flag=sum(r['flagged_clock'] for r in data)
        text.append(f'| {b}×{h}/{n}/{d} | {dt.removeprefix("torch.")} | M{alg} | {median(controls):.2f} | '+
                    ' | '.join(f'{vals[k]:.2f}' for k in vals)+f' | {flag}/{len(data)} |')
        csvrows.append(dict(B=b,H=h,L=n,D=d,dtype=dt,algorithm=alg,baseline_us=median(controls),**{k+'_us':v for k,v in vals.items()},clock_flagged=flag))
    text+=['','Aggregate paired candidate/control ratios (less than 1 is faster):','',
           '| Path | τ0 | τ2 | τ4 | τ8 | per-row τ0 |','|---|---:|---:|---:|---:|---:|']
    for alg in (1,3,4):
        ratios=[]
        for label in ('tau0','tau2','tau4','tau8','row0'):
            ratios.append(median(r['results'][label]['us']/r['results']['control']['us']
                                 for r in lazy if r.get('test')=='timing' and r['algorithm']==alg and r['candidate']==label))
        text.append(f'| M{alg} | '+' | '.join(f'{r:.4f}' for r in ratios)+' |')
    text+=['','Maximum absolute output drift from the baseline on the timed shape matrix:','',
           '| Path | τ0 | τ2 | τ4 | τ8 | per-row τ0 |','|---|---:|---:|---:|---:|---:|']
    for alg in (1,3,4):
        delta=[]
        for label in ('tau0','tau2','tau4','tau8','row0'):
            delta.append(max(r['delta'] for r in lazy if r.get('test')=='lazy_delta' and r['algorithm']==alg and r['label']==label))
        text.append(f'| M{alg} | '+' | '.join(f'{r:.6g}' for r in delta)+' |')
    text+=['','All variants were measured as built, including the rejected per-row binary. '
           'Per-row positive thresholds were not pursued after the tau0 register-spill failure. '
           'The four warp-vote thresholds received the complete legacy fixture matrix despite their negative aggregate timing result. '
           'Tau8 is not an Ada default; no special-case timing cell overrides the zero-regression and repeatability gates.']
    standard=[x for x in load(folder/'baseline-timing.jsonl') if x.get('test')=='timing']
    assert len(standard)==624
    standard_cells=defaultdict(list)
    for r in standard:
        standard_cells[(tuple(r['shape']),r['dtype'],r['algorithm'])].append(r)
    standard_rows=[]
    for (shape,dt,alg),records in standard_cells.items():
        assert len(records)==8
        a=[r['results']['control']['us'] for r in records]; b=[r['results']['standard']['us'] for r in records]
        standard_rows.append(dict(shape=str(shape),dtype=dt,algorithm=alg,baseline_us=median(a),standard_us=median(b),
                                  paired_ratio=median(y/x for x,y in zip(a,b)),flags=sum(r['flagged_clock'] for r in records)))
    with (folder/'standard-table.csv').open('w',newline='',encoding='utf8') as fp:
        writer=csv.DictWriter(fp,fieldnames=standard_rows[0]);writer.writeheader();writer.writerows(standard_rows)
    text+=['','### Release standard-rescaling guard','',
           'A separate eight-pair AB/BA guard covers the same 78 shape/dtype/path cells with standard rescaling in v0.6 '
           'against the frozen v0.5.1 DLL, with bitwise output assertions before timing. Full cells are in standard-table.csv.','',
           '| Path | median paired v0.6/v0.5.1 ratio | minimum/maximum cell median ratio |','|---|---:|---|']
    for alg in (1,3,4):
        ratios=[r['results']['standard']['us']/r['results']['control']['us'] for r in standard if r['algorithm']==alg]
        cells=[r['paired_ratio'] for r in standard_rows if r['algorithm']==alg]
        text.append(f'| M{alg} | {median(ratios):.4f} | {min(cells):.4f} / {max(cells):.4f} |')
    memory=[v[s] for r in standard for v in r['results'].values() for s in ('before','after')]
    text+=['',f"Standard-guard peak observed NVML usage {max(s['used_mib'] for s in memory):.1f} MiB; "
           f"peak Torch allocation {max(s['peak_allocated_mib'] for s in memory):.1f} MiB and reservation {max(s['peak_reserved_mib'] for s in memory):.1f} MiB. "
           'This includes the 1×16/16384/128 bucket and is well below the 16 GiB device limit.']
    with (folder/'lazy-table.csv').open('w',newline='',encoding='utf8') as fp:
        writer=csv.DictWriter(fp,fieldnames=csvrows[0]); writer.writeheader(); writer.writerows(csvrows)
    all_times=[r['results'][name] for r in lazy if r.get('test')=='timing' for name in r['results']]
    text+=['',f"Lazy sweep telemetry: SM {min(v[s]['sm'] for v in all_times for s in ('before','after'))}–{max(v[s]['sm'] for v in all_times for s in ('before','after'))} MHz; "
           f"temperature {min(v[s]['temp'] for v in all_times for s in ('before','after'))}–{max(v[s]['temp'] for v in all_times for s in ('before','after'))} °C. "
           'Clock-flagged pairs remain in the table; see raw power/throttle fields before interpreting small differences. '
           'There is no promotion to a new dense default, so the conditional ten-shape Sage/Flash recheck is not triggered; '
           'the v0.5.1 head-to-head evidence remains the last validated direct comparison.','',
           '## Experiment B: explicit contract and correctness','',
           'The host CSR is validated for row bounds, terminal nnz, unique monotone columns and key bounds, then copied to '
           'plan-owned device memory. Flattened per-head rows or explicit all-head broadcast are supported. '
           'A logical block is 64×64, implemented by two 64×32 physical tiles. Sparse masks skip staging and score computation for excluded KV blocks. '
           'Empty rows execute no score loop and write exact zero O and **negative infinity LSE**. '
           'LSE layout is contiguous B,H,Lq FP32. Inputs/output retain the original BHLD/BLHD stride contract.','',
           'Cost-aware mode sorts complete (query block, head, batch) work items by descending CSR row length, with index tie breaking. '
           'The immutable permutation has no counter and no graph-replay state. Static and cost-aware modes otherwise execute the same kernel. '
           'Creation and destruction are outside graph capture; forward is allocation-free.','']
    sparse=load(folder/'sparse.jsonl'); cases=[x for x in sparse if x.get('test')=='sparse']
    assert len(cases)==448 and all(x['passed'] for x in cases)
    assert all(r['error']<=(.005 if x['dtype']=='torch.float16' else .04) and r['lse_error']<3e-4 for x in cases for r in x['results'])
    long_graphs=[x for x in load(folder/'graphs-long.jsonl') if x.get('test')=='graphs_long']
    assert len(long_graphs)==8 and all(x['passed'] and x['replays']==1000 for x in long_graphs)
    edges=[]
    for label in ('standard','tau0','tau2','tau4','tau8'):
        rows=[x for x in load(folder/f'{label}-torch-edges.jsonl') if x.get('test') in ('torch_empty','torch_batched_cross')]
        assert len(rows)==32 and all(x['passed'] for x in rows)
        edges.extend(rows)
    text += [f"All {len(cases)} logical fixtures × two schedules passed: FP16/BF16, D64/80/128/160, "
             'L127/128/129/1000/4096/8192/16384, all kept, all empty, local2/4/8, sink+local, vertical+diagonal band, '
             'uneven per-head dense/sparse/empty rows and descending CSR. Full masks were additionally checked against dense M1. '
             'Static/sorted outputs and LSE were bitwise identical. '
             f"Maximum output error {max(r['error'] for x in cases for r in x['results']):.6g}; "
             f"maximum finite LSE error {max(r['lse_error'] for x in cases for r in x['results']):.6g}. "
             'Each schedule passed 1,000 deterministic native graph replays and 1,000 dispatcher graph replays at L129; '
             'the same 1,000-native + 1,000-dispatcher gate also passed at L8192 and L16384, both FP16/BF16 and both schedules (16,000 additional long-shape replays). '
             'empty outputs/LSE contain zero NaNs.','',
             f'{len(edges)} additional stable-Torch edge cases cover all-empty CPU CSR with zero col_idx length and '
             'B2/H3 transposed BLHD cross attention (Lq129/Lkv77), broadcast/per-head CSR, both schedules and both dtypes '
             'across the release and four tau builds. The batched masks include empty rows and descending columns.','',
             'Exact synthetic mask definitions: local-k keeps the current query block and its preceding k−1 KV blocks; '
             'sink+local adds KV block 0 to a four-block lookback; vertical+diagonal keeps columns divisible by 8 and query-block ±1; '
             'uneven heads divisible by 4 are dense, with other heads using one-eighth-density random rows and every eleventh row empty. '
             'The scheduling benchmark omits those empty rows and uses exactly 25% dense heads + 75% one-eighth-density heads.','',
             '## Experiment B: latency and amortized build cost (microseconds)','',
             'These timings use FP16 BHLD-contiguous inputs. Flash is forced to the FlashAttention SDPA backend. Flash and dense M1/M4 compute **full dense attention**, '
             'whereas the sparse path computes the explicit CSR mask. They are throughput baselines, not interchangeable masked-output controls. '
             'Correctness is against masked dense FP32. M4 remains quantized and fails its pre-existing quality gate. '
             'Canonical CSR and plan-build costs are medians of eight synchronous host trials with alternating static-first/sorted-first order (build-timing.jsonl); CSR construction includes deterministic random-mask selection and sorting in Python, and plan cost includes descriptor/result-buffer allocation, validation and metadata transfer. Earlier seven-trial estimates remain in the kernel timing records. '
             'Amortized totals are native sparse device time + (CSR build + plan build)/steps, excluding input generation and inference-framework overhead.','',
             '| B×H/L/D | density | Flash | Dense M1 | Dense M4 | Static sparse | Sorted sparse | CSR build | Static plan | 1 step total | 28 steps/step | sparse speedup Flash/M1/M4 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    data=load(folder/'sparse-timing.jsonl'); groups=defaultdict(list); ragged=defaultdict(list)
    construction=defaultdict(list)
    for r in load(folder/'build-timing.jsonl'):
        if r.get('test')=='build': construction[(tuple(r['shape']),r['density'],r['ragged'])].append(r)
    assert len(construction)==18 and all(len(v)==8 for v in construction.values())
    samples=[v[s] for x in data if x.get('test')=='timing' for v in x['results'].values() for s in ('before','after')]
    for r in data:
        if r.get('experiment')=='sparse': groups[(tuple(r['shape']),r['density'])].append(r)
        elif r.get('experiment')=='ragged': ragged[tuple(r['shape'])].append(r)
    # Individual replay events are authoritative for ragged p95. The earlier
    # 30-replay batch means remain in sparse-timing.jsonl for cross-checking.
    ragged=defaultdict(list)
    individual=[r for r in load(folder/'ragged-events.jsonl') if r.get('experiment')=='ragged_events']
    assert len(individual)==512
    for r in individual: ragged[tuple(r['shape'])].append(r)
    csvrows=[]
    for (shape,density),records in groups.items():
        vals={name:median(r['results'][name]['us'] for r in records if r['candidate']==name) for name in ('sparse','scheduled','M1','M4')}
        flash=median(r['results']['control']['us'] for r in records)
        builds=construction[(shape,density,False)]
        csr_us=median(r['csr_us'] for r in builds); plan_us=median(r['static'] for r in builds)
        sorted_us=median(r['sorted'] for r in builds)
        sparse_us=vals['sparse']; costs=csr_us+plan_us
        b,h,n,d=shape
        text.append(f'| {b}×{h}/{n}/{d} | {density*100:g}% | {flash:.2f} | {vals["M1"]:.2f} | {vals["M4"]:.2f} | {sparse_us:.2f} | {vals["scheduled"]:.2f} | {csr_us:.2f} | {plan_us:.2f} | {sparse_us+costs:.2f} | {sparse_us+costs/28:.2f} | '+
                    '/'.join(f'{v/sparse_us:.2f}×' for v in (flash,vals['M1'],vals['M4']))+' |')
        csvrows.append(dict(B=b,H=h,L=n,D=d,density=density,flash_us=flash,**{k+'_us':v for k,v in vals.items()},csr_us=csr_us,plan_us=plan_us,scheduled_plan_us=sorted_us,step1_us=sparse_us+costs,step28_us=sparse_us+costs/28,
                            sorted_step1_us=vals['scheduled']+csr_us+sorted_us,sorted_step28_us=vals['scheduled']+(csr_us+sorted_us)/28))
    with (folder/'sparse-table.csv').open('w',newline='',encoding='utf8') as fp:
        writer=csv.DictWriter(fp,fieldnames=csvrows[0]);writer.writeheader();writer.writerows(csvrows)
    text+=['','Sorted schedule preparation and amortization:','',
           '| B×H/L/D | density | Sorted plan build | Sorted 1 step | Sorted / step over 28 |',
           '|---|---:|---:|---:|---:|']
    for r in csvrows:
        text.append(f'| {r["B"]}×{r["H"]}/{r["L"]}/{r["D"]} | {r["density"]*100:g}% | {r["scheduled_plan_us"]:.2f} | {r["sorted_step1_us"]:.2f} | {r["sorted_step28_us"]:.2f} |')
    if samples and 'used_mib' in samples[0]:
        text += ['',f"Sparse benchmark peak observed NVML usage {max(s['used_mib'] for s in samples):.1f} MiB; "
                 f"peak Torch allocation {max(s['peak_allocated_mib'] for s in samples):.1f} MiB, "
                 f"peak reservation {max(s['peak_reserved_mib'] for s in samples):.1f} MiB. Long 16,384-token shapes fit comfortably in 16 GiB.",'']
    text+=['','### Ragged static versus cost-aware scheduling','',
           '25% dense heads + 75% one-eighth-density heads, explicit per-head CSR. '
           '256 alternating AB/BA pairs per shape, one CUDA event interval per individual graph replay. '
           'p95 is the nearest-rank 95th percentile of those 256 individual latencies. All event handles are initialized before timing; '
           'clock/temperature/power snapshots cover each 16-pair chunk. The previous 32-pair batch-mean protocol is retained in sparse-timing.jsonl.','',
           '| B×H/L/D | Static median | Static p95 | Sorted median | Sorted p95 | paired median speedup | clock flags |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for shape,records in ragged.items():
        a=[r['results']['control']['us'] for r in records]; b=[r['results']['sorted']['us'] for r in records]
        speed=median(x/y for x,y in zip(a,b));bs,h,n,d=shape
        text.append(f'| {bs}×{h}/{n}/{d} | {median(a):.2f} | {p95(a):.2f} | {median(b):.2f} | {p95(b):.2f} | {speed:.3f}× | {sum(r["flagged_clock"] for r in records)} |')
    text+=['','Ragged build-cost amortization (eight alternating static/sorted-first host trials):','',
           '| L | CSR build | Static plan | Sorted plan | Static 1 step | Sorted 1 step | Static / step over 28 | Sorted / step over 28 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for shape,records in ragged.items():
        a=median(r['results']['control']['us'] for r in records); b=median(r['results']['sorted']['us'] for r in records)
        builds=construction[(shape,None,True)]
        csr_us=median(r['csr_us'] for r in builds); pa=median(r['static'] for r in builds); pb=median(r['sorted'] for r in builds)
        ca=csr_us+pa; cb=csr_us+pb
        text.append(f'| {shape[2]} | {csr_us:.2f} | {pa:.2f} | {pb:.2f} | {a+ca:.2f} | {b+cb:.2f} | {a+ca/28:.2f} | {b+cb/28:.2f} |')
    gains={shape[2]:median(r['results']['control']['us']/r['results']['sorted']['us'] for r in rows) for shape,rows in ragged.items()}
    text+=['',f"The measured sorted-worklist ratio is {gains[8192]:.4f}× at 8192 and {gains[16384]:.4f}× at 16384. "
           'Use cost-aware ordering for the tested uneven 8K bucket only after mask/plan reuse amortizes preparation; '
           'the 16K evidence does not justify a scheduling speedup claim. '
           'The uniform-density table shows near-linear savings from skipped blocks, with an all-kept overhead check close to dense performance.']
    text+=['','## Deployment and integration recommendation','',
           'Keep stock SDPA as the application fallback and standard rescaling in MagwingAttention. '
           'M3/M4 remain explicit research options because the original numerical gate is still failing. '
           'The complete warp-vote tau fixture results above do not establish a model-quality pass. '
           'Tau0 also remains opt-in research because it offers no aggregate speed win.','',
           'Integrate sparse attention only where the model supplies an exact block mask. Cache immutable CSR plans across a denoising sequence '
           'and compare the 28-step amortized cost, not just the kernel column. The measured plan-construction wrapper also includes descriptor and result-buffer allocation overhead. Prefer static scheduling for uniform masks unless a measured '
           'ragged case favors sorting enough to repay schedule creation. Prewarm outside capture and hold the plan through graph destruction. '
           'Use captured graph replay or native immutable C plans to avoid rebuilding the Torch bridge CSR-content cache key on every eager step. '
           'A changed mask requires a new plan and graph recapture. '
           'All-kept overhead and mask-build costs are real; small or changing masks can lose despite a fast sparse kernel. '
           'Reported speedups are attention-device ratios, not measured end-to-end image-generation speedups.','',
           'Limits: only SM89 is hardware tested; no image-generation/model-quality run is included in this phase; '
           'no new Sage head-to-head is claimed; dense v1 has no LSE output; uniform/lazy medians use replay batch means while ragged p95 uses individual events; '
           'the separate per-row trial has spills and is not release eligible. This is a validated sparse inference prototype, not automatic model sparsification.','',
           '## GPU release','',
           'See `after-nvidia-smi.txt` and `orphan-check.txt` for the final desktop memory/utilization and process snapshot. '
           'All graphs and plans are destroyed, streams synchronized, Python benchmark processes exited, and no benchmark worker is retained.','']
    report.write_text('\n'.join(text),encoding='utf8')
    print(report)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);parser.add_argument('report',type=Path)
    args=parser.parse_args();main(args.folder,args.report,Path(__file__).resolve().parents[1])
