#!/usr/bin/env python3
"""Assemble public accepted stock-control artifacts; no private inputs."""
import argparse,gzip,hashlib,json,pathlib,shutil,tarfile
HERE=pathlib.Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def save(p,v):p.write_text(json.dumps(v,sort_keys=True,indent=2)+'\n')
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--accepted-run',type=pathlib.Path,required=True)
    ap.add_argument('--output',type=pathlib.Path,required=True)
    ap.add_argument('--commit',required=True)
    a=ap.parse_args();assert len(a.commit)==40 and all(c in '0123456789abcdef' for c in a.commit)
    a.output.mkdir(parents=True,exist_ok=False)
    stage=a.output/'glyph-01-02-03-04-24-user-linux-x86_64';stage.mkdir();pins={}
    for ds in ['Git','CPython']:
        delivery=stage/'deliveries'/ds
        shutil.copytree(a.accepted_run/'deliveries'/f'{ds}-stock-control',delivery)
        spec=json.loads((delivery/'TRUSTED.json').read_bytes());assert spec['packer']=='stock'
        assert sha(delivery/'bsc-decoder')=='48db65f74c415715688471482dfd75acb9ace9743b7c134e0d34d661eccd2a12'
        snapshot=json.loads((HERE/'accepted_runtime/SOURCE_MANIFEST.json').read_bytes())['files']
        for name,record in snapshot.items():
            source=delivery/name if name=='handoff.py' else a.accepted_run/'payloads'/f'{ds}-stock'/'kit'/name
            assert sha(HERE/'accepted_runtime'/name)==record['sha256']
            assert sha(source)==record['sha256'],(ds,name,'runtime differs from committed source')
        req=stage/'requests'/f'{ds}.json';req.parent.mkdir(exist_ok=True)
        shutil.copyfile(a.accepted_run/'requests'/f'{ds}-primary.json',req)
        cap=stage/'fixtures'/f'{ds}-capsule.json';cap.parent.mkdir(exist_ok=True)
        shutil.copyfile(a.accepted_run/'flows'/ds/'r0-stock-control/result-capsule.json',cap)
        oracle=json.loads((a.accepted_run/'oracle'/f'{ds}-ORACLE.json').read_bytes())
        pins[ds+'-stock']={'delivery':delivery.relative_to(stage).as_posix(),'trust_sha256':sha(delivery/'TRUSTED.json'),'request':req.relative_to(stage).as_posix(),'request_sha256':sha(req),'capsule':cap.relative_to(stage).as_posix(),'capsule_sha256':sha(cap),'count':oracle['full_overlapping_count'],'files':oracle['source_files_sha_checked'],'offsets':oracle['selected_concat_offsets_numeric'],'matches':[{'path':x['path'],'offset':x['offset']} for x in oracle['selected_path_offsets_numeric_concat_order']]}
    for name in ['demo.py','manual_check.py','README_RU.md','README_EN.md','PUBLIC_NUMBERS.json']:shutil.copyfile(HERE/name,stage/name)
    (stage/'extras').mkdir();shutil.copyfile(HERE/'glyph-search',stage/'extras/glyph-search')
    (stage/'samples').mkdir();(stage/'samples/codec.bin').write_bytes((b'GLYPH public generated round-trip sample.\n'+bytes(range(32,127))+b'\n')*1024)
    save(stage/'PINNED.json',pins)
    save(stage/'SOURCE_COMMIT.json',{'commit':a.commit,'base_commit':'71a5524efd36dfe43b624395e5c721455c31808f','native_tools_commit':'5fb6fb0c7d825a1070c7d48f70d6533f7e10cd28','codec_commit':'6542faafd0c235975e77e219c77f8227f770fe91','codec_patched':False,'proposed_tag':'glyph-01-02-03-04-24-v0.1.0-rc1'})
    for p in stage.rglob('*'):
        if p.is_file():p.chmod(0o755 if p.name=='bsc-decoder' else 0o644)
    save(stage/'FILES.json',{p.relative_to(stage).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)} for p in stage.rglob('*') if p.is_file() and p.name!='FILES.json'})
    out=a.output/(stage.name+'.tar.gz')
    with out.open('xb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6) as gz:
        with tarfile.open(fileobj=gz,mode='w|',format=tarfile.GNU_FORMAT) as tar:
            for p in sorted(stage.rglob('*')):
                if not p.is_file():continue
                m=tar.gettarinfo(str(p),arcname=stage.name+'/'+p.relative_to(stage).as_posix());m.uid=m.gid=0;m.uname=m.gname='root';m.mtime=0
                with p.open('rb') as f:tar.addfile(m,f)
    out.with_name(out.name+'.sha256').write_text(sha(out)+'  '+out.name+'\n')
    print(json.dumps({'filename':out.name,'bytes':out.stat().st_size,'sha256':sha(out),'source_commit':a.commit}))
if __name__=='__main__':main()
