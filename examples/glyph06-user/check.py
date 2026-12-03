#!/usr/bin/env python3
"""Nine full-answer checks using only this unpacked offline supply."""
import pathlib,sys,os,json,hashlib,tempfile,shutil,re,subprocess,tarfile,traceback
B=pathlib.Path(__file__).resolve().parent
os.environ['PATH']=str(B/'bin')+os.pathsep+os.environ.get('PATH','/usr/bin:/bin')
os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,str(B/'code'))
from bench import Trial,load,put

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    for line in (B/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1);p=B/name
        if pathlib.PurePosixPath(name).is_absolute() or '..' in pathlib.PurePosixPath(name).parts:raise ValueError('Unsafe checksum path')
        assert p.is_file() and sha(p)==expected,'Checksum mismatch: '+name
    assert sha(B/'sources/openssl-3.1.2.zip')=='c2722c5864e7c0cfb7fdd08c84ef183ee1e891dc9d3cb0d29932a5b8542dc566'
    # Each invocation uses a new recipient state below the unpacked supply.
    root=pathlib.Path(tempfile.mkdtemp(prefix='run-',dir=B));answers=[]
    try:
        queries=load(B/'protocol/PROFILE.json')['query_order'];assert len(queries)==3
        for engine in ['glyph','zstd-stream','zstd-keep']:
            w=root/engine;w.mkdir();(w/'outputs').mkdir()
            if engine=='glyph':
                shutil.copytree(B/'data/index',w/'index');shutil.copyfile(B/'protocol/ADMITTED.json',w/'boundaries.json')
            else:
                shutil.copyfile(B/'data/corpus.tar.zst',w/'corpus.tar.zst')
                if engine=='zstd-keep':
                    with (w/'decode.stdout').open('wb') as so,(w/'decode.stderr').open('wb') as se:
                        argv=[str(B/'bin/zstd'),'-d','-f',str(w/'corpus.tar.zst'),'-o',str(w/'retained.tar')]
                        r=subprocess.run(argv,stdout=so,stderr=se)
                    put(w/'decode.command.json',{'argv':argv,'exit_code':r.returncode});assert r.returncode==0
                    with tarfile.open(w/'retained.tar') as arc:arc.extractall(w/'retained',filter='data')
            t=Trial(w,engine)
            try:
                # Separate algorithm, including overlapping byte matches in each file.
                expected={q:sorted([path,m.start(),q] for path,b in t.data.items() for m in re.finditer(b'(?='+re.escape(q.encode())+b')',b)) for q in queries}
                assert [len(expected[q]) for q in queries]==[0,1,20]
                assert expected==t.oracle
                for i,q in enumerate(queries,1):
                    row=t.query(q,i);assert row['all_positions_equal'] and row['byte_check']
                    answers.append({'engine':engine,'case':i,'count':row['count'],'paths_offsets_match':True,'byte_check':True,'backend_exit_codes':row['exit_codes']})
                    print(f"{engine} case={i} count={row['count']} paths_offsets=PASS bytes=PASS backend_exit={row['exit_codes'][0]}",flush=True)
                assert t.data['openssl-3.1.2/apps/ocsp.c'][39272:39277]==b'FIXME'
                assert ['openssl-3.1.2/apps/ocsp.c',39272,'FIXME'] in expected[queries[2]]
            finally:t.close()
        assert len(answers)==9
        receipt={'ok':True,'answers':9,'expected_counts':[0,1,20],'all_paths_offsets_match':True,'byte_check':True,'control':{'path':'openssl-3.1.2/apps/ocsp.c','offset':39272,'query':'FIXME'},'rows':answers,'exit_code':0,'work':str(root),'benchmark_repeated':False}
        put(root/'RECEIPT.json',receipt)
        print('CONTROL path=openssl-3.1.2/apps/ocsp.c offset=39272 bytes=FIXME PASS')
        print('OVERALL PASS answers=9/9 counts=0/1/20 exit=0')
        print('Logs: '+str(root))
        return 0
    except BaseException:
        put(root/'FAIL.json',{'traceback':traceback.format_exc()});raise

if __name__=='__main__':raise SystemExit(main())
