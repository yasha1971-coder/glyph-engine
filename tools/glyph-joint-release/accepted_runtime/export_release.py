"""Compatibility export only. Existing codecs/writers, no format or index tuning."""
from pathlib import Path
import sys,json,hashlib,array,tempfile,contextlib,io,shutil,time
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def export(index,out,tool,research,expected_raw,expected_pin):
 index=Path(index);out=Path(out);tool=Path(tool);research=Path(research);raw=expected_raw.encode();assert hashlib.sha256(raw).hexdigest()==expected_pin;expected=json.loads(raw);assert expected['format']=='glyph-search-index-v2';out.mkdir();sys.path.insert(0,str(tool/'tools'));sys.path.insert(0,str(research));import rlbwt_container_v2 as r2;import rlbwt_rank_v2 as rank2
 from rlbwt_container_v1 import encode_bwt
 from rlbwt_rank_blocks_v1 import build_rank_index
 checks=rank2.inspect_rank(index/'bwt.rlbwt.rank');assert checks['source_rlb2_sha256']==digest(index/'bwt.rlbwt') and checks['source_rlb2_bytes']==(index/'bwt.rlbwt').stat().st_size
 start=time.perf_counter();capture=io.StringIO()
 with contextlib.redirect_stdout(capture),tempfile.TemporaryDirectory(dir=out.parent,prefix='export-bwt-') as t:
  t=Path(t);canon=t/'canonical';body=t/'physical';r2.decode_file(index/'bwt.rlbwt',canon);rows=0;sentinels=0
  with canon.open('rb') as src,body.open('xb') as dst:
   src.seek(r2.BWT_HEADER.size)
   while block:=src.read(1<<20):
    a=array.array('H');a.frombytes(block)
    if sys.byteorder!='little':a.byteswap()
    if any(x==0 or x>256 for x in a):raise ValueError('unsupported logical BWT symbol')
    sentinels+=a.count(256);rows+=len(a);dst.write(bytes(x if x<256 else 0 for x in a))
  assert sentinels==1 and rows==expected['corpus_bytes']+1
  encode_bwt(body,out/'bwt.rlbwt');build_rank_index(out/'bwt.rlbwt',out/'bwt.rlbwt.rank',8192)
 shutil.copyfile(index/'locate_core_s128.bin',out/'locate_core_s128.bin')
 for name,spec in expected['files'].items():
  if (out/name).stat().st_size!=spec['bytes'] or digest(out/name)!=spec['sha256']:raise ValueError('export differs from independently fixed release part '+name)
 (out/'manifest.json').write_bytes(raw);assert digest(out/'manifest.json')==expected_pin
 return {'ok':True,'seconds':time.perf_counter()-start,'core_sha256':expected_pin,'all_release_parts_byte_identical':True,'LOC2_unchanged':True,'writer_stdout':capture.getvalue()}
