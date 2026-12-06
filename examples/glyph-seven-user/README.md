# Seven-operation accepted offline delivery

Download glyph-seven-lf-memo-candidate-final-linux-x86_64.tar.gz and its .sha256 from this release. Verify with sha256sum -c, extract, enter glyph-monolit, then run:

```sh
python3 -B run.py all
```

Expected: `OVERALL PASS operations=7/7 exit=0`. Each operation 1, 2, 3, 4, 5, 6, 24 also prints PASS exit=0. This checks seven separate functional operations, not a single end-to-end performance benchmark.

Ubuntu 24.04 WSL / Linux x86-64, Python 3.12+, bash, tar, gzip, coreutils and working bubblewrap are required. No compiler, network or author checkout is needed. Runtime programs, public fixtures and third-party notices are in the asset. Operation 24 uses upstream stock bsc.

DELIVERY.json pins the manually accepted asset and its source/binary. The archive is unchanged from the 6 December manual acceptance. Its internal experimental/local labels describe its creation before publication. This delivery commit records the exact accepted wrapper and replaces the native reader source with the exact accepted bounded LF-memo source; it does not rebuild or repack the accepted archive. The native source in candidate-source is identical to src/rlbwt_full_query_locate_server_v1.cpp.
