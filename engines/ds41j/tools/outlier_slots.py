"""Report declared JANGT outlier slots. Reads only the v1 header and TOC."""

import argparse
import os
from pathlib import Path
import stat
import struct
import sys

# include/ds41j_pack.h, little-endian PackHeader and PackEntry.
HEADER = struct.Struct("<8s10I4Q64x")
ENTRY = struct.Struct("<128s4I6Q")


def scan(path):
    with path.open("rb", buffering=0) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("expected a regular rank file")
        raw = os.pread(stream.fileno(), HEADER.size, 0)
        if len(raw) != HEADER.size:
            raise ValueError("short header")
        magic, version, rank, world, count, *_, toc, data, size, total = HEADER.unpack(raw)
        if magic != b"DS41JHT1" or version != 1 or world not in (1, 2, 4) or rank >= world:
            raise ValueError("invalid v1 rank header")
        if (
            not 0 < count <= 262144
            or toc < HEADER.size
            or toc + count * ENTRY.size > data
            or data % 4096
            or data + size != total
            or total != info.st_size
        ):
            raise ValueError("invalid table bounds or file size")
        best, name, tables = 0, "-", 0
        for start in range(0, count, 1024):
            length = min(count - start, 1024) * ENTRY.size
            block = os.pread(stream.fileno(), length, toc + start * ENTRY.size)
            if len(block) != length:
                raise ValueError("short table")
            for field, dtype, _, ndim, _, experts, slots, _, _, offset, nbytes in ENTRY.iter_unpack(
                block
            ):
                key, terminator, _ = field.partition(b"\0")
                if not terminator or not key or offset + nbytes > size:
                    raise ValueError("invalid tensor entry")
                if key.endswith(b".jt_ocol"):
                    if ndim != 2 or dtype != 4 or not experts or nbytes != experts * slots * 4:
                        raise ValueError("invalid I32 outlier table")
                    if tables == 0 or slots > best:
                        best, name = slots, key.decode("ascii")
                    tables += 1
        return rank, best, tables, name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    status = 0
    for path in parser.parse_args().files:
        try:
            rank, count, tables, tensor = scan(path)
            flag = " OVER_LIMIT" if count > 8 else ""
            print(
                f"{path.name} rank={rank} max_slots={count} tables={tables} tensor={tensor}{flag}"
            )
            if count > 8:
                status = 1
        except (ValueError, OSError) as error:
            print(f"{path.name} ERROR {error}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
