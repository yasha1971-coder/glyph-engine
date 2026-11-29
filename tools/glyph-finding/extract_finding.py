#!/usr/bin/env python3
"""Select one data-only finding from the published joint capsule format."""
import argparse,base64,hashlib,json,pathlib,sys

def require(value,message):
    if not value:raise ValueError(message)
def digest(data):return hashlib.sha256(data).hexdigest()
def unique_object(items):
    out={}
    for key,value in items:
        require(key not in out,'duplicate JSON key');out[key]=value
    return out
def parse(data):return json.loads(data,object_pairs_hook=unique_object)
def extract(capsule,manifest,expected_pin,target,output):
    body=manifest.read_bytes();require(len(body)<=4*1024*1024 and digest(body)==expected_pin,'independent manifest SHA mismatch')
    docs=parse(body);raw=capsule.read_bytes();require(len(raw)<=4*1024*1024,'capsule too large')
    cap=parse(raw);require(set(cap)=={'schema','files'} and cap['schema']=='joint-data-result-v1','unsupported capsule')
    require(set(cap['files'])=={'query.bin','results/index-result.json','results/registry-result.json'},'unsupported capsule coverage')
    q=base64.b64decode(cap['files']['query.bin'],validate=True)
    iraw=base64.b64decode(cap['files']['results/index-result.json'],validate=True)
    reg=parse(base64.b64decode(cap['files']['results/registry-result.json'],validate=True));index=parse(iraw)
    require(q and len(q)<=1024 and all(32<=x<=126 for x in q),'unsupported query bytes')
    require(not any(q[:i]==q[-i:] for i in range(1,len(q))),'self-overlap query unsupported in No5 profile')
    require(index['query_hex']==q.hex() and index['query_sha256']==reg['query_sha256']==digest(q),'capsule query binding mismatch')
    require(reg['index_result_sha256']==digest(iraw) and reg['documents_sha256']==expected_pin,'capsule index/documents binding mismatch')
    require(reg['count']==index['count'],'capsule count mismatch')
    rows=[x for x in reg['matches'] if x['path']==target];require(len(rows)==1,'path must select exactly one returned finding')
    row=rows[0];path=pathlib.PurePosixPath(row['path'])
    require(not path.is_absolute() and str(path)==row['path'] and path.parts and all(x not in ['.','..'] for x in path.parts) and '\\' not in row['path'],'unsafe path')
    entry=next(x for x in docs['files'] if x['path']==row['path'])
    require(type(row['offset']) is int and 0<=row['offset'] and row['offset']+len(q)<=entry['size']<=16*1024*1024,'offset/file outside No5 profile')
    require(entry['concat_start']+row['offset'] in index['offsets'],'file offset differs from native global offset')
    finding={'source_id':expected_pin,'path':row['path'],'offset':row['offset'],'query_hex':q.hex()}
    output.mkdir(parents=True,exist_ok=False);receipt=output/'finding.json'
    receipt.write_bytes((json.dumps(finding,sort_keys=True,separators=(',',':'))+'\n').encode())
    (output/'finding.json.sha256').write_text(digest(receipt.read_bytes())+'  finding.json\n',encoding='ascii')
    return finding

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capsule',type=pathlib.Path,required=True);ap.add_argument('--manifest',type=pathlib.Path,required=True);ap.add_argument('--expect-manifest-sha256',required=True);ap.add_argument('--path',required=True);ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args()
    try:
        result=extract(a.capsule,a.manifest,a.expect_manifest_sha256,a.path,a.output)
        print(json.dumps({'ok':True,'finding':result,'output':str(a.output),'origin_or_full_count_verified':False},sort_keys=True));return 0
    except Exception as e:print(json.dumps({'ok':False,'error':str(e)}),file=sys.stderr);return 1
if __name__=='__main__':sys.exit(main())
