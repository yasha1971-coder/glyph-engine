"""Fixed GLYPH #6 complete-workflow benchmark; no source edits or network."""
import argparse,bisect,hashlib,json,os,pathlib,resource,shutil,subprocess,sys,tarfile,tempfile,time,traceback,zipfile
B=pathlib.Path(__file__).resolve().parents[1]
def load(p):return json.loads(p.read_bytes())
def put(p,v):p.write_text(json.dumps(v,sort_keys=True,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def command(args,log,cwd=None):
    with log.with_suffix('.stdout').open('wb') as out,log.with_suffix('.stderr').open('wb') as err:
        start=time.perf_counter_ns();r=subprocess.run([str(a) for a in args],cwd=cwd,stdout=out,stderr=err)
    put(log.with_suffix('.command.json'),{'argv':[str(a) for a in args],'cwd':str(cwd) if cwd else None,'exit_code':r.returncode,'ns':time.perf_counter_ns()-start})
    assert r.returncode==0,(args,r.returncode)

class Trial:
    def __init__(self,work,engine):
        self.work=work;self.engine=engine;self.g=B/'tools/glyph';self.u=B/'tools/ugrep/bin/ugrep'
        self.m=load(B/'protocol/ADMITTED.json');self.rows=self.m['files'];self.oracle=load(B/'protocol/ORACLE.json')['matches'];self.starts=[x['concat_offset'] for x in self.rows]
        # Controller bytes loaded before timer, identical for every profile.
        with zipfile.ZipFile(B/'sources/openssl-3.1.2.zip') as z:self.data={x['path']:z.read(x['path']) for x in self.rows}
        assert all(hashlib.sha256(self.data[x['path']]).hexdigest()==x['sha256'] for x in self.rows)
        self.server=None;self.native=[];self.commands=[]
    def prepare(self):
        start=time.perf_counter_ns();w=self.work;tree=w/'input';tree.mkdir()
        assert sha(B/'sources/openssl-3.1.2.zip')==self.m['archive_sha256']
        with zipfile.ZipFile(B/'sources/openssl-3.1.2.zip') as z:
            for x in self.rows:
                p=tree/x['path'];p.parent.mkdir(parents=True,exist_ok=True);data=z.read(x['path']);assert hashlib.sha256(data).hexdigest()==x['sha256'];p.write_bytes(data)
        self.source_extract_ns=time.perf_counter_ns()-start
        if self.engine=='glyph':
            with (w/'concat.bin').open('wb') as dest:
                for x in self.rows:dest.write((tree/x['path']).read_bytes());dest.write(b'\x01')
            assert sha(w/'concat.bin')==self.m['concat_sha256']
            shutil.copyfile(B/'protocol/ADMITTED.json',w/'boundaries.json')
            command(['python3','-B',self.g/'glyph-search','build',w/'concat.bin','--out',w/'index'],w/'build')
            self.statebytes=sum(p.stat().st_size for p in (w/'index').rglob('*') if p.is_file())+(w/'boundaries.json').stat().st_size
        elif self.engine.startswith('zstd'):
            tar=w/'corpus.tar'
            with tarfile.open(tar,'w',format=tarfile.USTAR_FORMAT) as archive:
                for x in self.rows:
                    t=tarfile.TarInfo(x['path']);t.size=x['bytes'];t.mode=0o644;t.uid=t.gid=0;t.mtime=0
                    with (tree/x['path']).open('rb') as f:archive.addfile(t,f)
            command(['zstd','--single-thread','-3','-f',tar,'-o',w/'corpus.tar.zst'],w/'compress')
            self.statebytes=(w/'corpus.tar.zst').stat().st_size
            if self.engine=='zstd-keep':
                command(['zstd','-d','-f',w/'corpus.tar.zst','-o',w/'retained.tar'],w/'decode')
                with tarfile.open(w/'retained.tar') as archive:archive.extractall(w/'retained',filter='data')
                self.statebytes+=sum(x['bytes'] for x in self.rows)
        else:
            command([B/'tools/ugrep/bin/ugrep-indexer','--hidden',tree],w/'indexer')
            indexes=sorted(tree.rglob('._UG#_Store'));assert indexes,'indexer created no index'
            self.indexbytes=sum(p.stat().st_size for p in indexes);self.statebytes=sum(x['bytes'] for x in self.rows)+self.indexbytes
        self.prepns=time.perf_counter_ns()-start
        put(w/'PREP.json',{'engine':self.engine,'ns':self.prepns,'state_bytes':self.statebytes,'index_bytes':getattr(self,'indexbytes',None),'note':'intermediate corpus/tar/input retained as trial evidence, excluded from required final state; preparation includes their creation'})
    def glyph_query(self,key):
        if self.server is None:
            sys.path.insert(0,str(self.g));import importlib.machinery,importlib.util
            loader=importlib.machinery.SourceFileLoader('stock_search',str(self.g/'glyph-search'));spec=importlib.util.spec_from_loader(loader.name,loader);stock=importlib.util.module_from_spec(spec);loader.exec_module(stock)
            _,parts=stock.load_index(self.work/'index',None)
            self.server_err=(self.work/'server.stderr').open('wb')
            args=[str(self.g/'build/rlbwt_full_query_locate_server_v1'),*[str(p) for p in parts]]
            self.commands.append(args);self.server=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.server_err)
        out=[];native=[];total=0
        for word in key.split('|'):
            self.server.stdin.write(word.encode().hex().encode()+b'\t65536\n');self.server.stdin.flush();line=self.server.stdout.readline();native.append(line.decode());fields=line.decode().rstrip('\n').split('\t')
            assert len(fields)==9 and fields[0]=='OK',line
            n,count=int(fields[4]),int(fields[3]);offs=[int(p) for p in fields[8].split(',') if p];assert n==count==len(offs) and fields[5]=='false';total+=count
            for off in offs:
                i=bisect.bisect_right(self.starts,off)-1;x=self.rows[i];local=off-x['concat_offset'];assert 0<=local<=x['bytes']-len(word)
                out.append([x['path'],local,word])
        assert total==len(out);return sorted(out),'\n'.join(native).encode(),b'',[0]
    def scan_query(self,key):
        args=[str(self.u),'--no-config','--hidden','-a','-U','-F','-o','-J1','--sort=name','--format=%f%t%z%t%b%t%o%~']
        for word in key.split('|'):args+=['-e',word]
        dec=None;dlog=None
        if self.engine=='zstd-stream':
            args+=['-z','-'];dargs=['zstd','-d','-c',str(self.work/'corpus.tar.zst')]
            dlog=tempfile.TemporaryFile();dec=subprocess.Popen(dargs,stdout=subprocess.PIPE,stderr=dlog);self.commands.append(dargs)
            r=subprocess.run(args,stdin=dec.stdout,capture_output=True);dec.stdout.close();rc=dec.wait();dlog.seek(0);de=dlog.read();dlog.close();assert rc==0,(rc,de)
        else:
            if self.engine=='ugrep-index':args+=['--index']
            args+=['-r','.'];tree=self.work/('retained' if self.engine=='zstd-keep' else 'input');r=subprocess.run(args,cwd=tree,capture_output=True)
        self.commands.append(args);assert r.returncode==0 or (r.returncode==1 and not r.stdout and not self.oracle[key]),(args,r.returncode,r.stderr.decode(errors='replace'))
        out=[]
        for line in r.stdout.decode('utf8').splitlines():
            path,member,offset,word=line.split('\t');path=member or path
            while path.startswith('./'):path=path[2:]
            out.append([path,int(offset),word])
        return sorted(out),r.stdout,r.stderr,[r.returncode]
    def query(self,key,i):
        start=time.perf_counter_ns()
        out,stdout,stderr,codes=self.glyph_query(key) if self.engine=='glyph' else self.scan_query(key)
        try:
            assert out==self.oracle[key],{'query':key,'expected':self.oracle[key],'actual':out}
            assert all(self.data[p][off:off+len(word)]==word.encode() for p,off,word in out)
        except BaseException:
            (self.work/'outputs'/f'{i:04d}.stdout').write_bytes(stdout);(self.work/'outputs'/f'{i:04d}.stderr').write_bytes(stderr)
            put(self.work/'outputs'/f'{i:04d}.mismatch.json',{'query':key,'expected':self.oracle[key],'actual':out});raise
        ns=time.perf_counter_ns()-start
        # Writing logs outside timer for every engine, with complete raw output retained.
        (self.work/'outputs'/f'{i:04d}.stdout').write_bytes(stdout);(self.work/'outputs'/f'{i:04d}.stderr').write_bytes(stderr)
        return {'i':i,'query':key,'ns':ns,'count':len(out),'positions_sha256':hashlib.sha256(json.dumps(out,separators=(',',':')).encode()).hexdigest(),'exit_codes':codes,'byte_check':True,'all_positions_equal':True}
    def close(self):
        if self.server:
            self.server.stdin.close();rc=self.server.wait();self.server_err.close();assert rc==0,rc
        put(self.work/'COMMANDS.json',self.commands)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--work',type=pathlib.Path,required=True);ap.add_argument('--engine',choices=['glyph','zstd-stream','zstd-keep','ugrep-index'],required=True);ap.add_argument('--gate',action='store_true');a=ap.parse_args()
    os.sched_setaffinity(0,{0});a.work.mkdir(parents=True,exist_ok=False);(a.work/'outputs').mkdir()
    try:
        t=Trial(a.work,a.engine);t.prepare();order=['FIXME','TODO','FIXME|TODO'] if a.gate else load(B/'protocol/QUERY_ORDER.json')['queries'];times=[]
        with (a.work/'RAW.jsonl').open('w') as raw:
            for i,key in enumerate(order,1):
                v=t.query(key,i);raw.write(json.dumps(v)+'\n');raw.flush();times.append(v)
                if i%25==0:put(a.work/'PROGRESS.json',{'i':i,'N':len(order),'engine':a.engine})
        t.close();put(a.work/'DONE.json',{'ok':True,'gate':a.gate,'engine':a.engine,'answers':len(times),'prep_ns':t.prepns,'query_ns':sum(x['ns'] for x in times),'state_bytes':t.statebytes,'resource_maxrss_KiB_self':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'resource_maxrss_KiB_children':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss})
    except BaseException:
        put(a.work/'FAIL.json',{'ok':False,'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
