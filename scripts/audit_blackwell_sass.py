#!/usr/bin/env python3
"""Clean-room Blackwell (sm_120a / sm_121a) SASS verifier.

Inspects compiled CUDA ELF/cubin binaries with `cuobjdump --dump-sass` and enforces:
  1. Zero odd uniform-register descriptor operands (`desc[UR1]`, `desc[UR3]`, ...) on
     `LDGSTS` instructions (a known CUDA 13.0 ptxas codegen hazard on Blackwell that
     causes `cudaErrorIllegalInstruction` at runtime).
  2. Zero local-memory register spills (`STL` / `LDL` instructions).
"""

import re
import subprocess
import sys
from pathlib import Path

RE_FUNC = re.compile(r"^\s*Function\s*:\s*(\S+)")
RE_ARCH = re.compile(r"code for (sm_\w+)")
RE_LDGSTS = re.compile(r"\bLDGSTS\b")
RE_DESC_UR = re.compile(r"desc\[UR(\d+)\]")
RE_SPILL = re.compile(r"\b(?:STL|LDL)(?:\.\w+)*\b")


def audit_binary(path: Path) -> tuple[int, int, int, list[str]]:
    proc = subprocess.Popen(
        ["cuobjdump", "--dump-sass", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    arch = "unknown"
    fn = "unknown"
    kernels = 0
    ldgsts_total = 0
    odd_ur: list[str] = []
    spill_count = 0
    spills_sample: list[str] = []

    assert proc.stdout is not None
    for line in proc.stdout:
        m_arch = RE_ARCH.search(line)
        if m_arch:
            arch = m_arch.group(1)
            continue
        m_fn = RE_FUNC.match(line)
        if m_fn:
            fn = m_fn.group(1)
            kernels += 1
            continue
        if RE_LDGSTS.search(line):
            ldgsts_total += 1
            for m_ur in RE_DESC_UR.finditer(line):
                ur = int(m_ur.group(1))
                if ur % 2 == 1:
                    odd_ur.append(f"{arch}::{fn}: {line.strip()}")
        if RE_SPILL.search(line):
            spill_count += 1
            if len(spills_sample) < 10:
                spills_sample.append(f"{arch}::{fn}: {line.strip()}")

    err = proc.stderr.read() if proc.stderr is not None else ""
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, ["cuobjdump", "--dump-sass", str(path)], stderr=err)

    return kernels, ldgsts_total, spill_count, odd_ur + spills_sample


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(f"Usage: {argv[0]} <binary.so|exe> [...]", file=sys.stderr)
        return 2
    failed = False
    for arg in argv[1:]:
        p = Path(arg)
        if not p.exists():
            print(f"FAIL {p}: file not found", file=sys.stderr)
            failed = True
            continue
        kernels, ldgsts_total, spill_count, issues = audit_binary(p)
        odd_issues = [x for x in issues if "LDGSTS" in x]
        status = "PASS" if (not odd_issues and spill_count == 0) else "FAIL"
        print(
            f"{status} {p.name}: kernels={kernels} ldgsts={ldgsts_total} "
            f"odd_ur_ldgsts={len(odd_issues)} local_mem_ops={spill_count}"
        )
        if status == "FAIL":
            failed = True
            for item in issues[:20]:
                print(f"  ! {item}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
