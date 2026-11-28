#!/usr/bin/env python3
"""Reproduce the unchanged upstream stock codec; not needed by recipients."""
import argparse,hashlib,pathlib,subprocess,tarfile
HERE=pathlib.Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--work',type=pathlib.Path,required=True);a=ap.parse_args();a.work.mkdir(parents=True,exist_ok=False)
source=HERE/'vendor/libbsc-base.tar.gz'
assert hashlib.sha256(source.read_bytes()).hexdigest()=='c8b6930f39ab45425c897924151d988115d3e71ce003f827870b4c12a8dcba4d'
with tarfile.open(source) as t:t.extractall(a.work,filter='data')
root=a.work if (a.work/'bsc.cpp').exists() else next(a.work.iterdir())
subprocess.run(['gcc','-O3','-march=native','-c','libbsc/bwt/libsais/libsais.c','-o','sais.o'],cwd=root,check=True)
cpp=sorted(str(p.relative_to(root)) for p in (root/'libbsc').rglob('*.cpp'))
target=a.work.resolve()/'bsc-stock'
subprocess.run(['g++','-O3','-march=native','-std=c++17','bsc.cpp',*cpp,'sais.o','-o',str(target)],cwd=root,check=True)
print(hashlib.sha256(target.read_bytes()).hexdigest()+'  '+str(target))
