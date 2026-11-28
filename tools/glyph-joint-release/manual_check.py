#!/usr/bin/env python3
"""Offline author acceptance: real frequent answer, semantic forged-count refusal."""
import argparse,base64,hashlib,importlib.util,json,os,pathlib,shutil,subprocess,sys,tempfile,time
ROOT=pathlib.Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def save(p,x):pathlib.Path(p).write_text(json.dumps(x,sort_keys=True,indent=2)+'\n')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['Git','CPython'],default='Git');ap.add_argument('--variant',choices=['stock'],default='stock');ap.add_argument('--work',type=pathlib.Path);a=ap.parse_args()
    os.sched_setaffinity(0,{0});os.environ.update(OMP_NUM_THREADS='1',GOMAXPROCS='1',PYTHONDONTWRITEBYTECODE='1')
    work=a.work.resolve() if a.work else pathlib.Path(tempfile.mkdtemp(prefix='glyph-joint-manual-'))/'run'
    key=a.dataset+'-'+a.variant;pins=json.loads((ROOT/'PINNED.json').read_bytes())[key]
    delivery=ROOT/pins['delivery'];request=ROOT/pins['request']
    assert sha(delivery/'TRUSTED.json')==pins['trust_sha256'] and sha(request)==pins['request_sha256']
    cmd=[sys.executable,str(delivery/'handoff.py'),'workflow','--delivery',str(delivery),'--expected-spec-sha',pins['trust_sha256'],
         '--request',str(request),'--expected-request-sha',pins['request_sha256'],'--work',str(work),'--isolate']
    start=time.perf_counter_ns();p=subprocess.run(cmd,capture_output=True);elapsed=(time.perf_counter_ns()-start)/1e9
    log=work.parent;log.mkdir(parents=True,exist_ok=True)
    (log/'workflow.stdout').write_bytes(p.stdout);(log/'workflow.stderr').write_bytes(p.stderr)
    save(log/'workflow.command.json',{'argv':cmd,'exit_code':p.returncode,'seconds':elapsed})
    assert p.returncode==0,p.stderr.decode(errors='replace')
    r=json.loads(p.stdout);assert r['ok'] and r['count']==pins['count'] and r['returned']==10 and r['files_verified']==pins['files']
    assert r['matches']==pins['matches'] and r['isolate'] and not r['sender_code_executed']
    spec=importlib.util.spec_from_file_location('joint_handoff',delivery/'handoff.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
    trusted=h.authentication(delivery,pins['trust_sha256']);req=json.loads(request.read_bytes())
    reject=work.parent/'forged-count';reject.mkdir(exist_ok=False)
    shutil.copytree(work/'B/kit',reject/'kit');shutil.copytree(work/'B/state/cache',reject/'state/cache')
    h.bind_request(reject,trusted,req)
    cap=json.loads((work/'result-capsule.json').read_bytes());core=json.loads(base64.b64decode(cap['files']['results/index-result.json']))
    claim=json.loads(base64.b64decode(cap['files']['results/registry-result.json']));core['count']+=1;claim['count']=core['count']
    raw=(json.dumps(core,sort_keys=True,separators=(',',':'))+'\n').encode();claim['index_result_sha256']=hashlib.sha256(raw).hexdigest()
    cap['files']['results/index-result.json']=base64.b64encode(raw).decode()
    cap['files']['results/registry-result.json']=base64.b64encode((json.dumps(claim,sort_keys=True,indent=2)+'\n').encode()).decode()
    transport=reject/'capsule.json';save(transport,cap);h.import_capsule(transport,reject,req,sha(transport))
    negative=h.verify(reject,'expected-count-rejection',check=False)
    assert negative.returncode==1 and b'count or coverage mismatch' in negative.stderr
    out={'ok':True,'dataset':a.dataset,'variant':a.variant,'count':r['count'],'returned':10,'files_verified':r['files_verified'],
         'matches':r['matches'],'byte_check':True,'isolate':True,'native_replay':True,'sender_code_executed':False,
         'expected_rejection':{'claimed_count':core['count'],'exit_code':negative.returncode,'reason':'count or coverage mismatch','transport_and_inner_hashes_recomputed':True},
         'full_positive_command_seconds':elapsed,'work':str(work)}
    save(log/'MANUAL_RESULT.json',out);print(json.dumps(out,sort_keys=True))
if __name__=='__main__':main()
