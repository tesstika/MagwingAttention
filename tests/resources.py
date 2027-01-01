# SPDX-License-Identifier: Apache-2.0
"""Check release-code invariants in cuobjdump output and the bank map."""
import argparse
import re
import subprocess


def mapping(d):
    width = d//8
    groups = min(8,width & -width)

    def segment(y,x):
        return y*width+(x ^ ((y//(8//groups)) & (groups-1)))

    for y in range(64):
        assert {segment(y,x) for x in range(width)} == set(range(y*width,(y+1)*width))
    for y in range(0,64,8):
        for x in range(width):
            assert len({segment(y+i,x)%8 for i in range(8)}) == 8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dll")
    args = parser.parse_args()
    def dump(option):
        return subprocess.check_output(["cuobjdump",option,args.dll],text=True)
    sass = dump("-sass")
    info = dump("-res-usage")
    assert "arch = sm_89" in sass
    assert not re.search(r"(?:LOCAL|STACK):[1-9]",info)
    assert "F2FP" in sass
    seen, v2, fused = set(), set(), set()
    for block in sass.split("Function : ")[1:]:
        symbol = block.splitlines()[0].strip()
        match = re.search(r"denseILi(\d+)E.*?Li(\d+)E",symbol)
        if not match:
            continue
        d,n = map(int,match.groups())
        dtype = "BF16" if "bfloat16" in symbol else "FP16"
        mapping(d)
        # PV reduces 16 elements per instruction. Packed QK reduces 32.
        hmma = block.count("HMMA.16816.F32")
        flags = [x=="1" for x in re.findall("Lb([01])E",symbol)]
        packed,rotary,signed,pv8,full = flags[:5]
        sparse = flags[5] if len(flags)>5 else False
        if sparse:
            line = info.split("Function "+symbol+":",1)[1].strip().splitlines()[0]
            resources = dict(re.findall(r"(\w+):(\d+)",line))
            assert resources["STACK"] == resources["LOCAL"] == "0", line
            assert "STG.E" in block, symbol
            print('sparse',d,dtype,n,line)
            continue
        exact = len(flags)>6 and flags[6]
        alg = 4 if pv8 else 3 if signed else 2 if packed else 1
        if packed:
            mapping(((d+31)//32)*16)
        dots = 2*((d+31)//32)*(n//16)
        corrected = len(flags)>8 and flags[8]
        inline = len(flags)>7 and flags[7]
        expected = (6 if corrected else 0 if pv8 else 2 if packed else 4)*(d//16)
        # D=40 uses three padded 16-channel QK products. The compiler
        # eliminates the sixth PV fragment because it has no output store.
        if exact and d==48:
            expected -= 1
        assert hmma == expected*(n//16), symbol
        if exact:
            v2.add((d,dtype,corrected))
            assert block.count("BAR.SYNC")== (1 if d in (48,256) else 2), symbol
        if inline:
            fused.add((d,dtype,full))
            assert signed and not pv8
            assert block.count("BAR.SYNC")== (3 if d==256 else 4), symbol
        assert block.count("IMMA.16832.S8.S8")== (dots if signed else 0), symbol
        assert block.count("QMMA.16832.F32.E4M3.E4M3")== (dots if alg==2 or (d==256 and pv8) else 0), symbol
        assert block.count("QMMA.16832.F16.E4M3.E4M3")== (d//8*(n//32) if pv8 and d!=256 else 0), symbol
        if pv8:
            mapping(16)
            assert block.count("BAR.SYNC")== (1 if full or d==256 else 2), symbol
            assert re.search(r"BAR\.SYNC[^;]+0x1, 0x80",block), symbol
        assert ("HMMA.16816.F32.BF16" in block) == (dtype == "BF16" and not pv8)
        if not pv8:
            assert "LDSM.16.MT88.4" in block
        for inst in ("LDSM.16.M88.4","LDGSTS.E.BYPASS.128","LDGDEPBAR","DEPBAR.LE","MUFU.EX2"):
            assert inst in block, (symbol,inst)
        line = info.split("Function "+symbol+":",1)[1].strip().splitlines()[0]
        resources = dict(re.findall(r"(\w+):(\d+)",line))
        assert resources["STACK"] == resources["LOCAL"] == "0", line
        assert int(resources["SHARED"]) == 2*n*((d if pv8 else 2*d)+(((d+31)//32)*32 if packed else 2*d)), line
        print(d,dtype,8 if exact else 9 if inline else alg,rotary,n,hmma,line)
        if not exact and not inline:
            seen.add((d,dtype,alg,rotary,full))
    assert v2 == {(d,t,False) for d in (48,64,80,96,128,160,256)
                  for t in ("FP16","BF16")} | {(128,"FP16",True)}
    assert fused == {(d,t,u) for d in (64,128,256)
                     for t in ("FP16","BF16") for u in (False,True)}
    assert seen == {(d,t,f,r,u) for f,r in ((1,False),(1,True),(2,False),(3,False),(4,False))
                    for d in ((64,128) if r else (64,80,96,128,160,256)) for t in ("FP16","BF16")
                    for u in ((False,True) if d in (64,128,256) and f>=3 else (False,))}


if __name__ == "__main__":
    main()
