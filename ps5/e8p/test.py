"""Opt-in network test: exact byte ranges, no checkpoint redistribution."""
import os, struct, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import requests
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'terminal/tools'))
from qwen4_strata_reader import Strata, decode_sk

url = ('https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/'
       '7075570aadec5c33168c9295521d032bc2b83c48/Qwen4-35B-A3B-Compact.strata')
size = 11489329152
os.environ.pop('Q4S_MANIFEST',None)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/'partial.strata'
    with path.open('wb') as f:
        f.truncate(size)  # sparse file, not a usable full checkpoint
        def copy(start, length):
            if not (0 <= start < start+length <= size and length <= 2**20):
                raise ValueError('bad range')
            span = f'{start}-{start+length-1}'
            with requests.get(url, headers={'Range':'bytes='+span},stream=True,timeout=45) as res:
                if res.status_code!=206 or res.headers.get('Content-Range')!=f'bytes {span}/{size}':
                    raise RuntimeError(f'range not served: {res.status_code}')
                data=res.content
            if len(data)!=length: raise EOFError(span)
            f.seek(start)
            f.write(data)
            return data
        header=copy(0,16384)
        sec=[struct.unpack_from('<QQ',header,32+64*i) for i in range(6)]
        copy(*sec[0])
        directory=copy(*sec[3])
        offset,length=struct.unpack_from('<QI',directory,8)
        copy(sec[4][0]+offset,length)
        copy(sec[1][0],2048)
    ref=Strata(str(path))
    if ref.tensors['sq.e8p_tables']['offset']!=0: raise ValueError('codebook moved')
    entry, body=ref.expert_raw(0,0)
    out=Path(tmp)/'out.bin'
    subprocess.run([sys.argv[1],path,sys.argv[2],out],check=True)
    y=np.fromfile(out,dtype='<f4')
    for rows,cols,start,result in [(1024,2048,1024,y[:1024]),(2048,512,entry[7],y[1024:])]:
        x=((np.arange(cols)%101-50)/64).astype('f')
        w=decode_sk(body[start:start+rows*cols//256*70],'S2_E8P',ref.e8p).reshape(rows,cols)
        expected=w.astype('d')@x
        if not np.all(np.isfinite(result)) or not np.any(expected): raise ValueError('invalid projection')
        np.testing.assert_allclose(result,expected,rtol=2e-5,atol=2e-5)
        print(rows,cols,'max_abs',np.max(np.abs(result-expected)))
