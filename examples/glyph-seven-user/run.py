"""Run one accepted operation, or check all seven from this unpacked supply."""
import pathlib,sys,json,subprocess,os,argparse,tempfile,hashlib,time
root=pathlib.Path(__file__).resolve().parent
profile=json.loads((root/'profile.json').read_bytes())
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('module',choices=[*profile,'all']);parser.add_argument('arguments',nargs=argparse.REMAINDER);a=parser.parse_args()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if a.module!='all':
 command=profile[a.module];os.execv(sys.executable,[sys.executable,str(root/command[0]),*command[1:],*a.arguments])
assert not a.arguments,'all does not accept operation arguments'
for path,spec in json.loads((root/'FILES.json').read_bytes()).items():
 p=root/path;assert p.is_file() and p.stat().st_size==spec['bytes'] and sha(p)==spec['sha256'],'Supply file differs: '+path
work=pathlib.Path(tempfile.mkdtemp(prefix='seven-run-',dir=root));(work/'tmp').mkdir()
env=dict(os.environ,TMPDIR=str(work/'tmp'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
expected=json.loads((root/'ACCEPTANCE.json').read_bytes());rows=[]
try:
 for number in ['1','2','3','4','5','6','24']:
  log=work/number;log.mkdir();cmd=[sys.executable,'-B',str(root/'run.py'),number];start=time.perf_counter_ns()
  with (log/'stdout.log').open('wb') as so,(log/'stderr.log').open('wb') as se:r=subprocess.run(cmd,cwd=root,env=env,stdout=so,stderr=se)
  row={'number':number,'argv':cmd,'exit_code':r.returncode,'functional_wall_seconds':(time.perf_counter_ns()-start)/1e9};text=(log/'stdout.log').read_text();assert r.returncode==0,(number,(log/'stderr.log').read_text())
  if number in ['1','2','3','4','24']:
   out=json.loads(text);assert out['ok'] and out['number']==int(number)
   if number!='24':
    assert out['count']==252 and out['offsets']==expected['Git']['offsets'] and out['isolate']
    if number!='2':assert out['byte_check']
    if number in ['3','4']:assert out['files_verified']==2255
    if number=='3':assert out['matches']==expected['Git']['matches']
    if number=='1':assert out['native_replay'] and not out['canonical_runtime_rebuilt']
   else:assert out['byte_check'] and out['codec']=='upstream-stock-bsc' and out['binary_sha256']==expected['bsc_sha256']
  elif number=='5':
   assert 'STANDALONE PASS path=compat/msvc.h offset=338' in text and 'STANDALONE REJECT offset=339 exit=1 reason=MISMATCH checksum_recomputed=true' in text and 'OVERALL PASS exit=0' in text
  else:
   assert text.count('paths_offsets=PASS bytes=PASS')==9 and 'OVERALL PASS answers=9/9 counts=0/1/20 exit=0' in text and 'CONTROL path=openssl-3.1.2/apps/ocsp.c offset=39272 bytes=FIXME PASS' in text
  (log/'receipt.json').write_text(json.dumps(row,indent=2)+'\n');rows.append(row);print('OPERATION '+number+' PASS exit=0',flush=True)
 receipt={'ok':True,'passed':7,'total':7,'rows':rows,'work':str(work),'benchmark_repeated':False,'scope':'seven separate functional operations from one archive; not an end-to-end performance benchmark'}
 (work/'RESULT.json').write_text(json.dumps(receipt,indent=2)+'\n');print('OVERALL PASS operations=7/7 exit=0');print('Logs: '+str(work))
except BaseException:
 import traceback
 (work/'FAIL.json').write_text(json.dumps({'rows':rows,'traceback':traceback.format_exc()},indent=2)+'\n');raise
