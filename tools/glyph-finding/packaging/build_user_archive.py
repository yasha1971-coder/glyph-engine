#!/usr/bin/env python3
"""Reproduce the byte-identical author-accepted No5 user archive."""
import argparse,gzip,hashlib,io,json,pathlib,tarfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
spec=json.loads((ROOT/'SOURCE_ASSET_MAP.json').read_bytes());files={}
for name,record in spec['delivered_source_files'].items():
    b=(ROOT/name).read_bytes();assert len(b)==record['bytes'] and sha(b)==record['sha256'];files[name]=b
b=(ROOT/spec['generated_source_metadata']).read_bytes();assert sha(b)==spec['generated_source_metadata_sha256'];files['SOURCE_COMMIT.json']=b
files['FILES.json']=(json.dumps({n:{'bytes':len(b),'sha256':sha(b)} for n,b in sorted(files.items())},sort_keys=True,indent=2)+'\n').encode()
out=a.output/spec['accepted_asset']
with out.open('xb') as f,gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0,compresslevel=6) as gz:
    with tarfile.open(fileobj=gz,mode='w|',format=tarfile.GNU_FORMAT) as tar:
        for name,b in sorted(files.items()):
            m=tarfile.TarInfo('glyph05-user-linux-x86_64/'+name);m.size=len(b);m.mode=0o644;m.uid=m.gid=0;m.uname=m.gname='root';m.mtime=0;tar.addfile(m,io.BytesIO(b))
h=sha(out.read_bytes());assert out.stat().st_size==spec['accepted_asset_bytes'] and h==spec['accepted_asset_sha256']
(a.output/(out.name+'.sha256')).write_bytes((h+'  '+out.name+'\n').encode());print(json.dumps({'ok':True,'bytes':out.stat().st_size,'sha256':h}))
