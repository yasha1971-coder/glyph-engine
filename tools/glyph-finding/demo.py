#!/usr/bin/env python3
"""Portable No5 examples; actual decisions use the unchanged accepted verifier."""
import argparse,hashlib,json,os,pathlib,shutil,subprocess,sys,tempfile,time,traceback
sys.dont_write_bytecode=True
from extract_finding import extract
ROOT=pathlib.Path(__file__).resolve().parent

def require(value,message):
    if not value:raise ValueError(message)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,value):p.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n',encoding='utf8')
def installed():
    for name,record in json.loads((ROOT/'FILES.json').read_bytes()).items():
        p=ROOT/name;require(p.is_file() and p.stat().st_size==record['bytes'] and sha(p)==record['sha256'],'installed file differs: '+name)
    return json.loads((ROOT/'meta/DEMO_PINS.json').read_bytes())
def call(receiver,receipt,pin,work,label):
    directory=work/label;directory.mkdir()
    argv=[sys.executable,'-I',str(ROOT/'toolkit/verify_finding.py'),'--backend','glyph','--root',str(receiver/'source'),'--manifest',str(receiver/'trusted/documents.json'),'--expect-manifest-sha256',pin,'--receipt',str(receipt)]
    begin=time.perf_counter_ns();p=subprocess.run(argv,capture_output=True,cwd=receiver)
    (directory/'stdout').write_bytes(p.stdout);(directory/'stderr').write_bytes(p.stderr)
    save(directory/'command.json',{'argv':argv,'exit_code':p.returncode,'seconds':(time.perf_counter_ns()-begin)/1e9,'benchmark':False})
    return p
def example(mode,work):
    pins=installed();pin=pins['manifest_sha256'];require(not work.exists(),'use a fresh work directory');work.mkdir(parents=True)
    receiver=work/'receiver';(receiver/'source'/pathlib.Path(pins['path']).parent).mkdir(parents=True)
    shutil.copyfile(ROOT/'example-source'/pins['path'],receiver/'source'/pins['path'])
    shutil.copytree(ROOT/'trusted',receiver/'trusted')
    require(sha(receiver/'source'/pins['path'])==pins['file_sha256'],'independently pinned example file differs')
    require(sha(receiver/'trusted/documents.json')==pin and (receiver/'trusted/manifest.sha256').read_text()==pin,'independent example manifest pin differs')
    inbox=receiver/'inbox'
    if mode=='standalone':shutil.copytree(ROOT/'packets/standalone',inbox)
    else:
        require(sha(ROOT/'examples/chain-capsule.json')==pins['chain_capsule_sha256'],'published chain fixture differs')
        extract(ROOT/'examples/chain-capsule.json',receiver/'trusted/documents.json',pin,pins['path'],inbox)
        for name in ['finding.json','finding.json.sha256']:
            require((inbox/name).read_bytes()==(ROOT/'packets/from-chain'/name).read_bytes(),'extracted finding differs from accepted chain packet')
    require(sha(inbox/'finding.json')==pins['finding_sha256'],'example receipt differs')
    row=json.loads((inbox/'finding.json').read_bytes())
    require(row['path']==pins['path'] and row['offset']==pins['offset'] and row['query_hex']==pins['query_hex'],'unexpected example finding')
    good=call(receiver,inbox/'finding.json',pin,work,'correct');require(good.returncode==0,'correct finding rejected; inspect logs')
    value=json.loads(good.stdout)
    require(value['ok'] and value['byte_check'] and value['whole_selected_file_sha_checked'] and value['file_sha256']==pins['file_sha256'] and value['offset']==row['offset'] and value['path']==row['path'],'incorrect positive response')
    forged=receiver/'forged';forged.mkdir();bad=dict(row,offset=row['offset']+1)
    f=forged/'finding.json';f.write_bytes((json.dumps(bad,sort_keys=True,separators=(',',':'))+'\n').encode())
    (forged/'finding.json.sha256').write_text(sha(f)+'  finding.json\n',encoding='ascii')
    negative=call(receiver,f,pin,work,'forged-offset');require(negative.returncode==1,'forged offset accepted')
    rejection=json.loads(negative.stderr);reason=rejection.get('error','')
    require('legacy byte verifier rejected: exit=2' in reason and 'offset='+str(bad['offset'])+' verified=False' in reason and 'MISMATCH' in reason,'unexpected refusal reason')
    prepared=sum((inbox/n).stat().st_size for n in ['finding.json','finding.json.sha256'])
    first=prepared+sum(p.stat().st_size for p in (ROOT/'toolkit').iterdir() if p.is_file())+(receiver/'trusted/documents.json').stat().st_size+(receiver/'trusted/manifest.sha256').stat().st_size
    require(prepared==231 and first==615209,'transfer profile differs from accepted values')
    require(sha(receiver/'source'/pins['path'])==pins['file_sha256'] and sha(receiver/'trusted/documents.json')==pin,'trusted receiver inputs changed')
    out={'ok':True,'scenario':mode,'path':row['path'],'offset':row['offset'],'query_hex':row['query_hex'],'byte_check':True,'positive_exit':0,'forged_offset':bad['offset'],'forged_exit':1,'forged_reason':reason,'checksum_recomputed':True,'prepared_transfer_bytes':prepared,'file_only_first_transfer_raw_bytes':first,'full_count_checked':False,'full_tree_checked':False,'verifier_unchanged':True,'work':str(work)}
    save(work/'RESULT.json',out)
    label='STANDALONE' if mode=='standalone' else 'FROM_CHAIN'
    print(label+' PASS path='+row['path']+' offset='+str(row['offset'])+' bytes='+bytes.fromhex(row['query_hex']).decode('ascii')+' exit=0')
    print(label+' REJECT offset='+str(bad['offset'])+' exit=1 reason=MISMATCH checksum_recomputed=true')
    print('TRANSFER prepared_bytes='+str(prepared)+' file_only_first_raw_bytes='+str(first))
    print('OVERALL PASS exit=0');print('Logs: '+str(work))
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('scenario',choices=['standalone','from-chain','check-supply']);ap.add_argument('--work',type=pathlib.Path);a=ap.parse_args();work=a.work.resolve() if a.work else pathlib.Path(tempfile.mkdtemp(prefix='glyph05-user-'))/'run'
    try:
        if a.scenario=='check-supply':
            installed();require(not work.exists(),'use a fresh work directory');work.mkdir(parents=True)
            for mode in ['standalone','from-chain']:
                cmd=[sys.executable,str(ROOT/'demo.py'),mode,'--work',str(work/mode)]
                p=subprocess.run(cmd,capture_output=True,cwd=ROOT)
                (work/(mode+'.stdout')).write_bytes(p.stdout);(work/(mode+'.stderr')).write_bytes(p.stderr)
                save(work/(mode+'.command.json'),{'argv':cmd,'exit_code':p.returncode})
                require(p.returncode==0,'supply example failed: '+mode)
                print(p.stdout.decode(),end='')
            print('SUPPLY PASS exit=0');print('Supply logs: '+str(work))
        else:example(a.scenario,work)
        return 0
    except Exception as e:
        if work.exists():save(work/'FAIL.json',{'error':str(e),'traceback':traceback.format_exc()})
        print('FAIL exit=1: '+str(e),file=sys.stderr);print('Logs: '+str(work),file=sys.stderr);return 1
if __name__=='__main__':sys.exit(main())
