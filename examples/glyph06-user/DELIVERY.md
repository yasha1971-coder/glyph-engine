# GLYPH #6 accepted offline delivery

Download the release asset glyph06-user-linux-x86_64.tar.gz. This Git directory
records its exact Python code and protocol; the large corpus, indexes and binaries
are in the release asset. After extracting it run `python3 -B check.py`.
Expected:9/9, count0/1/20 per workflow, all paths/byte offsets match, FIXME in
apps/ocsp.c at39272, overall exit0. Ubuntu24.04 WSL/Linux x86-64, Python3.12,
system runtime libraries as listed in DEPENDENCIES.json. No compiler or network.

Accepted archive:52532063 bytes, SHA-256
515cb5342251a645abbac6d1562c7589fb4d596dd963bacbd8373e7b32b30b0c.
Its code/checksums are unchanged from Yakov's manual acceptance. Native core
origin is4cda3c8948c8fb019abe787e02f5b46be4e96076, also this commit's parent.
This delivery commit does not rebuild or change that core. All data are the
public OpenSSL3.1.2 NUL-free common subset. No private inputs or author logs.
