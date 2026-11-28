#!/usr/bin/env python3
"""Offline examples for five existing mechanisms; no search/index algorithm here."""
import argparse,hashlib,importlib.util,json,os,pathlib,shutil,subprocess,sys,tempfile,time
ROOT=pathlib.Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def require(v,s):
    if not v:raise ValueError(s)
def save(p,v):pathlib.Path(p).write_text(json.dumps(v,sort_keys=True,indent=2)+'\n')
def checked_files():
    files=json.loads((ROOT/'FILES.json').read_bytes())
    for name,s in files.items():
        p=ROOT/name;require(p.is_file() and p.stat().st_size==s['bytes'] and sha(p)==s['sha256'],'installed file SHA/size mismatch: '+name)
def helper(delivery):
    spec=importlib.util.spec_from_file_location('accepted_handoff',delivery/'handoff.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def run(a):
    os.sched_setaffinity(0,{0});os.environ.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',GOMAXPROCS='1')
    checked_files();pin=json.loads((ROOT/'PINNED.json').read_bytes())[a.dataset+'-stock'];delivery=ROOT/pin['delivery'];h=helper(delivery)
    spec=h.authentication(delivery,pin['trust_sha256']);require(spec['packer']=='stock','main codec must be upstream stock bsc')
    work=a.work.resolve() if a.work else pathlib.Path(tempfile.mkdtemp(prefix='glyph-release-'))/'run'
    require(not work.exists(),'use a new work folder')
    if a.command=='chain':
        command=[sys.executable,str(ROOT/'manual_check.py'),'--dataset',a.dataset,'--variant','stock','--work',str(work)]
        begin=time.perf_counter_ns();p=subprocess.run(command,capture_output=True)
        log=work.parent;log.mkdir(parents=True,exist_ok=True);(log/'chain.stdout').write_bytes(p.stdout);(log/'chain.stderr').write_bytes(p.stderr)
        save(log/'chain.command.json',{'argv':command,'exit_code':p.returncode,'seconds':(time.perf_counter_ns()-begin)/1e9})
        require(p.returncode==0,p.stderr.decode(errors='replace'));out=json.loads(p.stdout);out['codec']='upstream-stock-bsc';return out
    if a.command=='codec':
        work.mkdir(parents=True);source=ROOT/'samples/codec.bin';archive=work/'sample.bsc';restored=work/'sample.restored'
        commands=[[str(delivery/'bsc-decoder'),'e',str(source),str(archive),'-e0','-b8'],[str(delivery/'bsc-decoder'),'d',str(archive),str(restored)]]
        for i,cmd in enumerate(commands):
            p=subprocess.run(cmd,capture_output=True);(work/f'{i}.stdout').write_bytes(p.stdout);(work/f'{i}.stderr').write_bytes(p.stderr);save(work/f'{i}.command.json',{'argv':cmd,'exit_code':p.returncode});require(p.returncode==0,'bsc failed')
        require(source.read_bytes()==restored.read_bytes(),'bsc restored bytes differ')
        return {'ok':True,'number':24,'codec':'upstream-stock-bsc','binary_sha256':sha(delivery/'bsc-decoder'),'source_bytes':source.stat().st_size,'archive_bytes':archive.stat().st_size,'restored_sha256':sha(restored),'byte_check':True,'work':str(work)}
    h.unpack(delivery,spec,work)
    request=json.loads((ROOT/pin['request']).read_bytes());h.bind_request(work,spec,request)
    if a.command=='evidence':
        cap=ROOT/pin['capsule'];h.import_capsule(cap,work,request,pin['capsule_sha256'])
        anchor=spec['anchor'];args=['python3','kit/glyph/glyph-evidence','verify-index','--tool','kit/glyph','--index','kit/index/core','--expect-index-sha256',anchor['core_sha256'],'--expect-corpus-sha256',anchor['corpus_sha256'],'--corpus-bytes',str(anchor['corpus_bytes']),'--query-file','kit/query.bin','--limit','10','--result','kit/results/index-result.json','--cache','evidence-cache']
        p=h.call(work,'standalone-evidence',args);v=json.loads(p.stdout)
        require(v['count']==pin['count'] and v['offsets']==pin['offsets'] and v['byte_check'] and v['native_replay'],'evidence result differs')
        return dict(v,number=1,isolate=True,work=str(work))
    query=a.text.encode('utf8') if a.text is not None else bytes.fromhex(request['query_hex'])
    require(query and len(query)<=1024 and 0 not in query and 1 not in query,'unsupported query')
    if a.command=='search':
        target=work/'kit/glyph/glyph-search';shutil.copyfile(ROOT/'extras/glyph-search',target);target.chmod(0o755)
        (work/'kit/query-user.bin').write_bytes(query)
        p=h.call(work,'standalone-search',['python3','kit/glyph/glyph-search','query','kit/index/core','--query-file','kit/query-user.bin','--limit',str(a.limit),'--expect-manifest-sha256',spec['anchor']['core_sha256']])
        return dict(json.loads(p.stdout),number=2,isolate=True,work=str(work))
    require(a.command in ['registry','bounded'],'unknown command')
    if a.command=='bounded':require(a.limit==10,'this example has a fixed K10 limit')
    process,err,manifest,data=h.start_search(work,spec)
    try:
        result,_,_=h.search_request(process,query,a.limit);offsets=h.validate_search(result,query,a.limit,manifest,data)
    finally:h.stop_search(process,err)
    out={'ok':True,'number':3 if a.command=='registry' else 4,'query_hex':query.hex(),'count':result['count'],'returned':len(offsets),'offsets':offsets,'byte_check':True,'files_verified':manifest['file_count'],'corpus_sha256':manifest['corpus_sha256'],'isolate':True,'work':str(work)}
    if a.command=='registry':out['matches']=result['matches'];out['restored_tree']=str(work/'search-restored')
    return out
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['evidence','search','registry','bounded','codec','chain']);ap.add_argument('--dataset',choices=['Git','CPython'],default='Git');ap.add_argument('--text');ap.add_argument('--limit',type=int,default=10);ap.add_argument('--work',type=pathlib.Path);a=ap.parse_args()
    require(0<=a.limit<=65536,'invalid limit')
    print(json.dumps(run(a),sort_keys=True))
if __name__=='__main__':
    try:main()
    except Exception as e:print(json.dumps({'ok':False,'error':str(e),'type':type(e).__name__}),file=sys.stderr);sys.exit(1)
