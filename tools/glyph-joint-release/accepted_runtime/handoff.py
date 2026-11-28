#!/usr/bin/env python3
"""Publisher-trusted receiver/driver. Capsules contain data only, never code.
Run in Ubuntu with --isolate. The delivery's TRUSTED.json SHA must be obtained
independently before running this script. This is a pinned-index semantic
profile, not GLYPH canonical rebuilding or a native feature of competitors.
"""
import argparse,base64,bisect,hashlib,json,os,pathlib,shutil,subprocess,sys,tarfile,time
def require(x,s):
    if not x:raise ValueError(s)
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def save(p,v):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,sort_keys=True,indent=2)+'\n')
def sandbox(root,args,creator=False):
    cmd=['bwrap','--unshare-all','--die-with-parent','--ro-bind','/usr','/usr','--ro-bind','/bin','/bin','--ro-bind','/lib','/lib','--ro-bind','/lib64','/lib64','--proc','/proc','--dev','/dev','--tmpfs','/tmp','--dir','/etc','--ro-bind','/etc/ld.so.cache','/etc/ld.so.cache','--bind',str(root),'/work','--ro-bind',str(root/'kit'),'/work/kit','--chdir','/work']
    if creator:cmd+=['--bind',str(root/'kit/results'),'/work/kit/results']
    if (root/'trusted.json').exists():cmd+=['--ro-bind',str(root/'trusted.json'),'/work/trusted.json']
    return cmd+list(map(str,args))
ENV=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',GOMAXPROCS='1')
def call(root,label,args,creator=False,check=True):
    cmd=sandbox(root,args,creator);start=time.perf_counter_ns()
    p=subprocess.run(cmd,capture_output=True,cwd=root,env=ENV)
    logs=root/'logs';logs.mkdir(exist_ok=True)
    (logs/(label+'.stdout')).write_bytes(p.stdout);(logs/(label+'.stderr')).write_bytes(p.stderr)
    save(logs/(label+'.json'),{'argv':cmd,'exit_code':p.returncode,'seconds':(time.perf_counter_ns()-start)/1e9,'sender_code_executed':False})
    if check:require(p.returncode==0,label+': '+p.stderr.decode(errors='replace')[-1800:])
    return p
def authentication(delivery,pin):
    require(sha(delivery/'TRUSTED.json')==pin,'independent base TRUSTED.json SHA mismatch')
    spec=json.loads((delivery/'TRUSTED.json').read_bytes())
    require(spec['schema']=='joint-delivery-v1','base schema')
    require(sha(delivery/'bsc-decoder')==spec['decoder_sha256'],'trusted decoder SHA mismatch')
    require(sha(pathlib.Path(__file__))==spec['handoff_sha256'],'trusted driver SHA mismatch')
    return spec
def unpack(delivery,spec,root):
    root.mkdir(parents=True,exist_ok=False)
    src=delivery/spec['archive']['filename'];arc=root/'base.tar.bsc'
    shutil.copyfile(src,arc)
    require(arc.stat().st_size==spec['archive']['bytes'] and sha(arc)==spec['archive']['sha256'],'base archive SHA/size mismatch')
    raw=root/'base.tar';start=time.perf_counter_ns()
    p=subprocess.run([str(delivery/'bsc-decoder'),'d',str(arc),str(raw)],capture_output=True,env=ENV)
    (root/'decode.stdout').write_bytes(p.stdout);(root/'decode.stderr').write_bytes(p.stderr)
    save(root/'decode.json',{'exit_code':p.returncode,'seconds':(time.perf_counter_ns()-start)/1e9})
    require(p.returncode==0,'base decoder rejected')
    require(raw.stat().st_size==spec['archive']['tar_bytes'] and sha(raw)==spec['archive']['tar_sha256'],'decoded base tar SHA/length mismatch')
    seen=set();manifest=spec['files']
    with tarfile.open(raw,'r:') as t:
        for m in t:
            r=pathlib.PurePosixPath(m.name)
            require(not r.is_absolute() and '..' not in r.parts and r.parts and r.parts[0]=='kit','unsafe tar member')
            if m.isdir():continue
            require(m.isfile(),'base links/special files forbidden')
            name='/'.join(r.parts[1:]);require(name in manifest and name not in seen,'base file coverage differs')
            info=manifest[name];require(m.size==info['bytes'] and m.size<=1<<30,'base member length differs')
            path=root/'kit'/name;path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as f:shutil.copyfileobj(t.extractfile(m),f,1<<20)
            require(sha(path)==info['sha256'],'base member SHA mismatch: '+name)
            path.chmod(info['mode']);seen.add(name)
    require(seen==set(manifest),'incomplete base')
    # Index/documents are publisher pinned before any request/result is introduced.
    a=spec['anchor'];require(sha(root/'kit/index/registry.json')==a['registry_sha256'],'registry identity')
    require(sha(root/'kit/index/documents.json')==a['documents_sha256'],'documents identity')
def bind_request(root,spec,request):
    q=bytes.fromhex(request['query_hex'])
    require(q and len(q)<=1024 and 0 not in q and 1 not in q and request['limit']==10,'unsupported request')
    require(hashlib.sha256(q).hexdigest()==request['query_sha256'],'agreed query SHA mismatch')
    a=spec['anchor'];t=dict(a,query_hex=q.hex(),query_sha256=request['query_sha256'],limit=request['limit'])
    (root/'kit/query.bin').write_bytes(q);(root/'kit/results').mkdir(exist_ok=True)
    save(root/'trusted.json',t)
    return q
def start_search(root,spec):
    kind=spec['engine'];a=spec['anchor'];entry='registry_native.py' if kind in ['mover','sdsl'] else 'registry.py'
    cmd=sandbox(root,['python3','kit/'+entry,'serve','--index','kit/index','--expected-index',a['registry_sha256'],'--expected-docs',a['documents_sha256'],'--recovered','search-restored'])
    err=(root/'search.stderr').open('xb');start=time.perf_counter_ns()
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1,env=ENV)
    line=p.stdout.readline();require(line,'search reader failed before READY: '+(root/'search.stderr').read_text(errors='replace')[-1400:])
    ready=json.loads(line);require(ready.get('ready'),'search not ready')
    m=json.loads((root/'kit/index/documents.json').read_bytes());data=bytearray()
    for d in m['files']:
        path=root/'search-restored'/d['path'];body=path.read_bytes()
        require(len(body)==d['size'] and hashlib.sha256(body).hexdigest()==d['sha256'],'A restored file SHA differs')
        data.extend(body);data.append(1)
    require(hashlib.sha256(data).hexdigest()==a['corpus_sha256'],'A recovered corpus SHA differs')
    save(root/'search-start.json',{'argv':cmd,'pid':p.pid,'ready':ready,'seconds_to_ready_and_all_file_SHA':(time.perf_counter_ns()-start)/1e9})
    return p,err,m,bytes(data)
def search_request(p,q,k):
    req=json.dumps({'op':'query','hex':q.hex(),'limit':k},separators=(',',':'))+'\n'
    t0=time.perf_counter_ns();p.stdin.write(req);p.stdin.flush();line=p.stdout.readline();result=json.loads(line);t1=time.perf_counter_ns()
    return result,t0,t1
def validate_search(result,q,k,m,data):
    require(result['ok'] and result['byte_check'] and len(result['matches'])==min(result['count'],k),'search result coverage')
    docs={d['path']:d for d in m['files']};positions=[]
    for hit in result['matches']:
        d=docs[hit['path']];p=d['concat_start']+hit['offset']
        require(type(hit['offset']) is int and 0<=hit['offset'] and hit['offset']+len(q)<=d['size'] and data[p:p+len(q)]==q,'path/boundary/byte mismatch')
        positions.append(p)
    require(positions==sorted(set(positions)),'offset order/duplicates')
    return positions
def stop_search(p,err):
    p.stdin.write('{"op":"quit"}\n');p.stdin.flush();p.stdin.close();code=p.wait();err.close();require(code==0,'search exit nonzero')
def capsule(root,out):
    raw={name:base64.b64encode((root/'kit'/name).read_bytes()).decode() for name in ['query.bin','results/index-result.json','results/registry-result.json']}
    save(out,{'schema':'joint-data-result-v1','files':raw})
    out.with_name(out.name+'.sha256').write_text(sha(out)+'  '+out.name+'\n')
def import_capsule(path,root,request,expected_transport_sha):
    require(sha(path)==expected_transport_sha,'capsule transport SHA mismatch')
    c=json.loads(pathlib.Path(path).read_bytes())
    require(set(c)=={'schema','files'} and c['schema']=='joint-data-result-v1','capsule schema')
    require(set(c['files'])=={'query.bin','results/index-result.json','results/registry-result.json'},'capsule data allow-list')
    for name,encoded in c['files'].items():
        data=base64.b64decode(encoded,validate=True);require(len(data)<=1<<20,'oversized capsule data')
        target=root/'kit'/name;target.parent.mkdir(parents=True,exist_ok=True)
        if name=='query.bin':require(data.hex()==request['query_hex'],'capsule query differs from agreed request')
        target.write_bytes(data)
def verify(root,label='verify',check=True):
    return call(root,label,['python3','kit/chain.py','verify','--trusted','trusted.json','--state','state'],check=check)
def workflow(a):
    delivery=pathlib.Path(a.delivery).resolve();spec=authentication(delivery,a.expected_spec_sha)
    require(sha(pathlib.Path(a.request))==a.expected_request_sha,'independent request SHA mismatch')
    request=json.loads(pathlib.Path(a.request).read_bytes());root=pathlib.Path(a.work).resolve();root.mkdir(parents=True,exist_ok=False)
    phases={};begin=time.perf_counter_ns();A=root/'A';B=root/'B';t=begin
    unpack(delivery,spec,A);phases['A_auth_decode_unpack_s']=(time.perf_counter_ns()-t)/1e9
    # Request is introduced only after the searchable base index was transferred.
    q=bind_request(A,spec,request);t=time.perf_counter_ns();p,err,m,data=start_search(A,spec)
    result,t0,t1=search_request(p,q,10);positions=validate_search(result,q,10,m,data);t2=time.perf_counter_ns()
    stop_search(p,err);phases['A_restore_and_search_s']=(time.perf_counter_ns()-t)/1e9
    require(result['count']>10,'primary chain request is not frequent')
    save(A/'search-result.json',result)
    t=time.perf_counter_ns();created=call(A,'create',['python3','kit/chain.py','create','--trusted','trusted.json','--state','creator-state','--search-result','search-result.json'],creator=True)
    phases['A_create_result_s']=(time.perf_counter_ns()-t)/1e9
    cap=root/'result-capsule.json';capsule(A,cap)
    t=time.perf_counter_ns();unpack(delivery,spec,B);bind_request(B,spec,request)
    # The receiver gets only the three allowed data files after its trusted base.
    copied=B/'received-capsule.json';shutil.copyfile(cap,copied)
    shutil.copyfile(cap.with_name(cap.name+'.sha256'),B/'received-capsule.json.sha256')
    shutil.copyfile(a.request,B/'agreed-request.json')
    (B/'agreed-request.json.sha256').write_text(a.expected_request_sha+'  agreed-request.json\n')
    require(sha(B/'agreed-request.json')==a.expected_request_sha,'B independent request SHA mismatch')
    import_capsule(copied,B,request,sha(cap))
    phases['B_auth_decode_unpack_and_data_s']=(time.perf_counter_ns()-t)/1e9
    t=time.perf_counter_ns();verified=verify(B);phases['B_independent_verify_s']=(time.perf_counter_ns()-t)/1e9
    v=json.loads(verified.stdout);require(v['count']==result['count'] and v['matches']==result['matches'] and v['files_verified']==m['file_count'],'fresh B answer differs')
    whole=(time.perf_counter_ns()-begin)/1e9
    r={'ok':True,'dataset':spec['dataset'],'engine':spec['engine'],'packer':spec['packer'],
       'count':v['count'],'matches':v['matches'],'concat_offsets':positions,'returned':len(positions),'files_verified':v['files_verified'],
       'byte_check':True,'native_replay':v['native_replay'],'sender_code_executed':False,'isolate':True,'canonical_runtime_rebuilt':False,
       'capsule_bytes':cap.stat().st_size,'capsule_sha256':sha(cap),'capsule_sidecar_bytes':cap.with_name(cap.name+'.sha256').stat().st_size,
       'request_bytes':pathlib.Path(a.request).stat().st_size,'request_sidecar_bytes':(B/'agreed-request.json.sha256').stat().st_size,
       'inner_whole_to_first_B_PASS_s':whole,
       'A_request_to_valid_returned_bytes_ns':t2-t0,'A_request_metric_scope':'diagnostic: count/exact SA-prefix independently checked after full native replay; use separate warm RAW for complete t2 latency',
       'phases':phases,'base_delivery_bytes':sum(p.stat().st_size for p in delivery.iterdir() if p.is_file()),
       'number1_profile':'glyph-index-result-v1','A':str(A),'B':str(B)}
    save(root/'RESULT.json',r);print(json.dumps(r,sort_keys=True))
def next_result(a):
    delivery=pathlib.Path(a.delivery).resolve();spec=authentication(delivery,a.expected_spec_sha)
    require(sha(pathlib.Path(a.request))==a.expected_request_sha,'independent next request SHA mismatch')
    request=json.loads(pathlib.Path(a.request).read_bytes());root=pathlib.Path(a.work).resolve();A=root/'A';B=root/'B'
    require((root/'RESULT.json').is_file(),'next request requires prior complete PASS')
    require((A/'kit/results').is_dir() and not (A/'kit/results-previous').exists(),'next request already used')
    (A/'kit/results').rename(A/'kit/results-previous');(A/'kit/results').mkdir()
    bind_request(A,spec,request)
    created=call(A,'next-create',['python3','kit/chain.py','create','--trusted','trusted.json','--state','next-creator-state'],creator=True)
    cap=root/'next-capsule.json';capsule(A,cap)
    # B already has verified base/index and its bound recovered corpus cache.
    start=time.perf_counter_ns();bind_request(B,spec,request)
    shutil.copyfile(cap,B/'next-capsule.json');shutil.copyfile(cap.with_name(cap.name+'.sha256'),B/'next-capsule.json.sha256')
    shutil.copyfile(a.request,B/'agreed-next-request.json')
    (B/'agreed-next-request.json.sha256').write_text(a.expected_request_sha+'  agreed-next-request.json\n')
    require(sha(B/'agreed-next-request.json')==a.expected_request_sha,'B next independent request SHA mismatch')
    import_capsule(B/'next-capsule.json',B,request,sha(cap))
    (B/'state/restored').rename(B/'state/restored-previous')
    p=verify(B,'next-verify');elapsed=(time.perf_counter_ns()-start)/1e9;v=json.loads(p.stdout)
    c=json.loads((A/'kit/results/index-result.json').read_bytes())
    require(v['count']==c['count'] and v['byte_check'] and v['native_replay'],'next independent answer differs')
    r={'ok':True,'dataset':spec['dataset'],'engine':spec['engine'],'packer':spec['packer'],'count':v['count'],'matches':v['matches'],
       'files_verified':v['files_verified'],'capsule_bytes':cap.stat().st_size,'capsule_sha256':sha(cap),'capsule_sidecar_bytes':cap.with_name(cap.name+'.sha256').stat().st_size,
       'request_bytes':pathlib.Path(a.request).stat().st_size,'request_sidecar_bytes':(B/'agreed-next-request.json.sha256').stat().st_size,'B_next_PASS_s':elapsed,
       'already_present':'publisher-authenticated base/index and prior verified index-bound corpus cache; all hashes revalidated',
       'new_query':True,'sender_code_executed':False,'isolate':True}
    save(root/'NEXT_RESULT.json',r);print(json.dumps(r,sort_keys=True))
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['workflow','next']);p.add_argument('--delivery',required=True);p.add_argument('--expected-spec-sha',required=True);p.add_argument('--request',required=True);p.add_argument('--expected-request-sha',required=True);p.add_argument('--work',required=True);p.add_argument('--isolate',action='store_true',required=True)
    a=p.parse_args();require(a.isolate,'isolation required');(workflow if a.mode=='workflow' else next_result)(a)
if __name__=='__main__':
    try:main()
    except Exception as e:print(json.dumps({'ok':False,'error':str(e),'type':type(e).__name__}),file=sys.stderr);sys.exit(1)
