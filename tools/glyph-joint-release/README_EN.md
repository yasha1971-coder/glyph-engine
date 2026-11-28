# GLYPH 1+2+3+4+24: offline review candidate

Receive an immutable source index, enter a new exact query, and send a data-only result to another engineer for offline verification. Download the user Linux x86-64 `.tar.gz` and compare its SHA-256 against a value obtained independently before extracting it.

Requirements: Ubuntu 24.04 x86-64 with AVX2, Python 3.12+, sh/bash, tar/gzip/coreutils, bubblewrap and the normal Ubuntu runtime libraries. Ready binaries are included; no compiler, network access or source checkout is needed. This is not a fully static distribution.

Run inside the extracted directory:

| Tool | Task | Command |
|---|---|---|
| 1 | Verify a received result using pinned corpus and index hashes | `python3 demo.py evidence` |
| 2 | Enter a new exact query in the supplied index | `python3 demo.py search --text ALLOC_GROW` |
| 3 | Restore and hash the source tree; return file paths and byte offsets | `python3 demo.py registry --text ALLOC_GROW` |
| 4 | Return the full count and up to ten checked positions | `python3 demo.py bounded --text ALLOC_GROW --limit 10` |
| 24 | Round-trip a generated public sample through upstream bsc | `python3 demo.py codec` |

Whole handoff, tool 24 → 3 → 2 → 4 → 1:

```bash
python3 demo.py chain
```

Expected: 252 matches, ten path/byte-offset pairs, 2,255 verified files, isolated native replay, and rejection of a forged count of 253 with exit 1 (`count or coverage mismatch`). The demonstration exits 0 after checking both outcomes. Add `--dataset CPython` for 248 matches, ten positions and 2,832 files; a forged 249 must fail. Every command prints its work directory containing actual commands and logs.

Tool 1 uses the existing pinned-index `verify-index` mode; it does not rebuild the canonical runtime. Trust the corpus/index/document/query hashes in the supplied pinned metadata only after authenticating the outer archive independently. Never take trust anchors from an incoming result. The result is data; sender-provided code is not executed. The isolated examples use bubblewrap. K10 selects the first ten matching suffixes and then numerically sorts their byte offsets, while retaining the full count.

The main codec is unchanged upstream bsc. The experimental codec patch and resident-lf reader are not included. The default reader previously missed the Pizza 5 ms latency target; this candidate establishes functional correctness, not a new latency win. The codec example is a small lossless round trip, not the Silesia speed benchmark. The download includes two demonstrations; its size is separate from the per-receiver benchmark transfer sizes in PUBLIC_NUMBERS.json.

Licenses and corpus provenance are included inside each authenticated kit. SOURCE_COMMIT.json identifies the release wrapper commit. Local author review and publication are separate steps.
