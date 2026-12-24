"""Find WIT caption matches in the training pool. Run with Python 3.11 on Linux."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import ctypes
import json
from pathlib import Path
import re
import subprocess
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

# Reject non-candidates before converting nearly a billion strings to Python.
# A true match must share the first six normalized bytes. Hand non-ASCII
# prefixes to Python so its Unicode lowercasing rules are authoritative.
FILTER = r"""
#include <stdint.h>
static uint32_t key(const unsigned char *p, const unsigned char *end) {
    uint32_t k = 1;
    int n = 0, space = 0;
    while (p < end && n < 6) {
        unsigned char c = *p++;
        if (c >= 128) return 0;
        if (c >= 'A' && c <= 'Z') c += 32;
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            if (space && n) {
                k = k * 37u + 32;
                if (++n == 6) break;
            }
            k = k * 37u + c;
            ++n;
            space = 0;
        } else space = 1;
    }
    return k & 1048575;
}
static unsigned char present[1048576];
void add(const unsigned char *p) {
    // The sixth byte can be a space. key() emits it on the next word.
    // The normalized input here always has at least 20 bytes.
    present[key(p,p+7)] = 1;
    present[0] = 1;
}
int candidates(int n, int wide, const void *offsets, const unsigned char *data, int *rows) {
    int found = 0;
    for (int i=0; i<n; i++) {
        int64_t a = wide ? ((int64_t*)offsets)[i] : ((int32_t*)offsets)[i];
        int64_t b = wide ? ((int64_t*)offsets)[i+1] : ((int32_t*)offsets)[i+1];
        if (present[key(data+a, data+b)]) rows[found++] = i;
    }
    return found;
}
"""


def plain(text):
    return " ".join(re.sub("[^a-z0-9 ]", " ", (text or "").lower()).split())


def prepare(lib, texts):
    global kernel, exact, prefix
    kernel = ctypes.CDLL(lib)
    kernel.add.argtypes = [ctypes.c_char_p]
    kernel.add.restype = None
    kernel.candidates.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 3
    exact, prefix = defaultdict(set), defaultdict(set)
    for i, s in enumerate(texts):
        t = plain(s)
        if len(t) >= 20:
            exact[t].add(i)
            kernel.add(t.encode())
        if len(t) >= 40:
            prefix[t[:40]].add(i)


def candidates(col):
    wide = pa.types.is_large_string(col.type)
    if not (wide or pa.types.is_string(col.type)):
        raise TypeError(col.type)
    _, offsets, data = col.buffers()
    rows = (ctypes.c_int * len(col))()
    n = kernel.candidates(len(col), wide, offsets.address + col.offset * (8 if wide else 4),
                          data.address, rows)
    return rows[:n]


def self_test(lib, texts):
    prepare(lib, texts)
    valid = [s for s in texts if len(plain(s)) >= 20]
    examples = valid + [plain(s) for s in valid] + [plain(s).replace(" ", " -- ") for s in valid]
    for dtype in (pa.string(), pa.large_string()):
        col = pa.array(["padding"] + examples, type=dtype).slice(1)
        if candidates(col) != list(range(len(examples))):
            raise ValueError("The prefilter rejected a known WIT match")


def scan(path):
    full, starts, total = set(), set(), 0
    for b in pq.ParquetFile(path).iter_batches(columns=["org_caption"], use_threads=False):
        col = b[0]
        for j in candidates(col):
            t = plain(col[j].as_py())
            full.update(exact.get(t, ()))
            starts.update(prefix.get(t[:40], ()))
        total += len(col)
    return total, full, starts


def run(files, wit, output, workers):
    texts = [row[0] for p in sorted(wit.glob("train-*.parquet"))
             for row in pq.read_table(p, columns=["text"])["text"].to_pylist()]
    assert len(texts) == 1024 and len(files) == 4627
    full, starts, rows = set(), set(), 0
    with tempfile.TemporaryDirectory() as tmp:
        lib = str(Path(tmp) / "filter.so")
        subprocess.run(["cc", "-shared", "-O3", "-fPIC", "-x", "c", "-", "-o", lib],
                       input=FILTER, text=True, check=True)
        self_test(lib, texts)
        with ProcessPoolExecutor(workers, initializer=prepare, initargs=(lib, texts)) as pool:
            for i, (count, matched, partial) in enumerate(pool.map(scan, files), 1):
                full.update(matched)
                starts.update(partial)
                rows += count
                if i % 250 == 0:
                    print(i, rows, len(full), len(starts - full), flush=True)
    assert rows == 940890257
    result = dict(rows=rows, files=len(files), exact=sorted(full), prefix=sorted(starts))
    output.write_text(json.dumps(result, indent=2) + "\n")
    print("Complete", rows, len(full), len(starts - full))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recap", type=Path)
    parser.add_argument("wit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    manifest = json.loads((Path(__file__).parent / "manifest.json").read_text())
    run([args.recap / row["path"] for row in manifest["files"]], args.wit, args.output, args.workers)
