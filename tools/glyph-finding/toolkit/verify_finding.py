#!/usr/bin/env python3
"""Experimental pinned-file binding. Actual byte decision delegates to legacy or rg."""
import argparse,hashlib,json,os,pathlib,stat,subprocess,sys,tempfile
HERE=pathlib.Path(__file__).resolve().parent
LEGACY_SHA='440a6259f53895df45951ab58be703561bfbb66eb9ebe421e94a576d8d58001f'
def require(v,s):
    if not v:raise ValueError(s)
def unique_object(items):
    out={}
    for key,value in items:
        require(key not in out,'duplicate JSON key');out[key]=value
    return out
def regular_bytes(path,cap):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        st=os.fstat(fd);require(stat.S_ISREG(st.st_mode) and st.st_size<=cap,'not a bounded regular file')
        with os.fdopen(fd,'rb',closefd=False) as f:b=f.read(cap+1)
        require(len(b)==st.st_size and len(b)<=cap,'file length changed');return b
    finally:os.close(fd)
def snapshot(root,parts,dest,expected_size,expected_sha):
    directory=os.open(root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            nxt=os.open(part,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=directory);os.close(directory);directory=nxt
        fd=os.open(parts[-1],os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=directory)
    finally:os.close(directory)
    h=hashlib.sha256();total=0
    try:
        st=os.fstat(fd);require(stat.S_ISREG(st.st_mode) and st.st_size==expected_size and expected_size<=16*1024*1024,'source type/length differs')
        with os.fdopen(fd,'rb',closefd=False) as src,dest.open('xb') as out:
            while total<=expected_size:
                b=src.read(min(65536,expected_size+1-total))
                if not b:break
                total+=len(b);h.update(b);out.write(b)
        require(total==expected_size and h.hexdigest()==expected_sha,'source file SHA/length mismatch')
    finally:os.close(fd)
    dest.chmod(0o400)
def verify(a):
    body=regular_bytes(a.manifest,4*1024*1024);pin=hashlib.sha256(body).hexdigest()
    require(pin==a.expect_manifest_sha256,'independent manifest SHA mismatch')
    m=json.loads(body,object_pairs_hook=unique_object);receipt=regular_bytes(a.receipt,4096)
    side=regular_bytes(pathlib.Path(str(a.receipt)+'.sha256'),512).decode('ascii').split()
    require(len(side)==2 and side[0]==hashlib.sha256(receipt).hexdigest() and side[1]==a.receipt.name,'receipt checksum mismatch')
    row=json.loads(receipt,object_pairs_hook=unique_object);require(type(row) is dict and set(row)=={'source_id','path','offset','query_hex'},'receipt coverage')
    require(row['source_id']==pin,'receipt source_id differs from independent manifest')
    path=row['path'];require(type(path) is str and '\\' not in path and '\0' not in path,'unsafe path')
    posix=pathlib.PurePosixPath(path);require(not posix.is_absolute() and posix.parts and str(posix)==path and all(x not in ['.','..'] for x in posix.parts),'unsafe path')
    files={x['path']:x for x in m['files']};require(path in files,'path absent from pinned manifest');selected=files[path]
    require(type(row['offset']) is int and row['offset']>=0 and type(row['query_hex']) is str,'invalid offset/query type')
    q=bytes.fromhex(row['query_hex']);require(q.hex()==row['query_hex'] and 1<=len(q)<=1024 and all(32<=x<=126 for x in q),'unsupported query bytes')
    require(not any(q[:i]==q[-i:] for i in range(1,len(q))),'self-overlap pattern unsupported in this profile')
    require(row['offset']+len(q)<=selected['size'],'offset outside pinned file')
    root=a.root.absolute()
    with tempfile.TemporaryDirectory(prefix='glyph05-snapshot-') as td:
        temp=pathlib.Path(td);source=temp/'source.bin';snapshot(root,posix.parts,source,selected['size'],selected['sha256'])
        if a.backend=='glyph':
            legacy=HERE/'replay_evidence_v1.py';require(hashlib.sha256(regular_bytes(legacy,65536)).hexdigest()==LEGACY_SHA,'legacy verifier SHA mismatch')
            evidence=temp/'evidence.json';evidence.write_text(json.dumps({'corpus_path':str(source),'corpus_sha256':selected['sha256'],'query_hex':q.hex(),'hits':[{'offset':row['offset']}]}))
            argv=[sys.executable,'-I',str(legacy),'--evidence',str(evidence)]
            p=subprocess.run(argv,capture_output=True)
            require(p.returncode==0 and p.stdout.splitlines()[-1:]==[b'MATCH VERIFIED'],'legacy byte verifier rejected: exit='+str(p.returncode)+' '+p.stdout.decode(errors='replace'))
        else:
            binary=a.rg or HERE/'rg/rg';env=dict(os.environ,LD_LIBRARY_PATH=str(HERE/'rg/lib'),LC_ALL='C.UTF-8')
            argv=[str(binary),'--no-config','--encoding','none','--color','never','--text','--fixed-strings','--only-matching','--byte-offset','--no-filename','--no-line-number','--no-heading','-j','1','--',q.decode('ascii'),str(source)]
            p=subprocess.run(argv,capture_output=True,env=env)
            require(p.returncode==0,'ripgrep rejected/no matches')
            hits=[]
            for line in p.stdout.splitlines():
                offset,sep,match=line.partition(b':');require(sep and match==q,'unexpected ripgrep frame');hits.append(int(offset))
            require(row['offset'] in hits,'ripgrep did not confirm selected offset')
        return {'ok':True,'backend':a.backend,'source_id':pin,'path':path,'offset':row['offset'],'query_hex':q.hex(),'file_sha256':selected['sha256'],'selected_file_bytes':selected['size'],'byte_check':True,'whole_selected_file_sha_checked':True,'full_tree_checked':False,'full_count_checked':False,'index_used':False,'backend_exit':p.returncode,'backend_argv':argv,'backend_stdout':p.stdout.decode(errors='replace')}
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--backend',choices=['glyph','rg'],required=True);ap.add_argument('--root',type=pathlib.Path,required=True);ap.add_argument('--manifest',type=pathlib.Path,required=True);ap.add_argument('--expect-manifest-sha256',required=True);ap.add_argument('--receipt',type=pathlib.Path,required=True);ap.add_argument('--rg',type=pathlib.Path);a=ap.parse_args()
    try:print(json.dumps(verify(a),sort_keys=True));return 0
    except Exception as e:print(json.dumps({'ok':False,'backend':a.backend,'error':str(e),'type':type(e).__name__}),file=sys.stderr);return 1
if __name__=='__main__':sys.exit(main())
