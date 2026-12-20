"""Opt-in network test: exact byte ranges, no checkpoint redistribution."""
import os, struct, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import requests
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'terminal/tools'))
from qwen4_strata_reader import Strata, decode_sk, fwht128_cols, ID_TO_NAME, SB_BYTES

url = ('https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/'
       '7075570aadec5c33168c9295521d032bc2b83c48/Qwen4-35B-A3B-Compact.strata')
size = 11489329152
os.environ.pop('Q4S_MANIFEST',None)
session = requests.Session()
session.mount("https://", requests.adapters.HTTPAdapter(max_retries=3))
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/'partial.strata'
    with path.open('wb') as f:
        f.truncate(size)  # sparse file, not a usable full checkpoint
        def copy(start, length):
            if not (0 <= start < start+length <= size and length <= 2**21):
                raise ValueError('bad range')
            span = f'{start}-{start+length-1}'
            with session.get(url, headers={'Range':'bytes='+span},stream=True,timeout=45) as res:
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
        copy(sec[1][0],2048)
        f.flush()
        ref = Strata(str(path))
        rng = np.random.default_rng(42)
        covered = set()
        for layer in (0, 20):
            prefix = f'model.language_model.layers.{layer}.mlp.'
            for name,t in ref.tensors.items():
                if name.startswith(prefix):
                    copy(sec[1][0]+t['offset'],t['bytes'])
            f.flush()
            gate = ref.get(prefix+'gate.weight')
            entries = ref.dir[layer*256:(layer+1)*256]
            # Select an input that exercises every codec in this layer, not forced IDs.
            for _ in range(1000):
                x = rng.standard_normal(2048).astype('f')
                logits = gate @ x
                order = np.argsort(-logits)
                ids = order[:8]
                pairs = {entries[i][1:3] for i in ids}
                if pairs == {e[1:3] for e in entries} and np.min(-np.diff(logits[order[:9]])) > 1e-5:
                    break
            else:
                raise RuntimeError('no stable route with codec coverage')
            covered.update(pairs)
            for i in ids:
                e = entries[i]
                copy(sec[4][0]+e[5],e[6])
            f.flush()
            inp, out = Path(tmp)/'input', Path(tmp)/'output'
            x.tofile(inp)
            subprocess.run([sys.argv[1],path,sys.argv[2],inp,str(layer),out],check=True)
            data = np.fromfile(out,dtype='<f4')
            np.testing.assert_array_equal(data[:8].view('<u4'),ids)
            weights = np.exp(logits[ids]-logits[ids[0]])
            weights /= weights.sum()
            np.testing.assert_allclose(data[8:16],weights,atol=2e-6)
            xr = fwht128_cols(x)
            def swiglu(g,u):
                return (g/(1+np.exp(-g)))*u
            vectors = []
            for i in ids:
                e, body = ref.expert_raw(layer,int(i))
                def matrix(start,code,rows,cols):
                    fmt = ID_TO_NAME[code]
                    end = start+rows*cols//256*SB_BYTES[fmt]
                    return decode_sk(body[start:end],fmt,ref.e8p).reshape(rows,cols)
                g,u = np.split(matrix(1024,e[1],1024,2048) @ xr,2)
                div = body[:1024].view('<f2').astype('f')
                vectors.append(matrix(e[7],e[2],2048,512) @ fwht128_cols(swiglu(g,u)/div))
            def shared(proj):
                return ref.get(prefix+'shared_expert.'+proj+'_proj.weight')
            act = swiglu(shared('gate') @ xr,shared('up') @ xr)
            vectors.append(shared('down') @ fwht128_cols(act))
            sg = ref.get(prefix+'shared_expert_gate.weight') @ x
            expected = weights @ np.stack(vectors[:8]) + vectors[8]/(1+np.exp(-sg))
            actual = data[16:].reshape(10,2048)
            if not np.isfinite(actual).all() or not np.any(expected):
                raise ValueError('bad MLP output')
            np.testing.assert_allclose(actual[:9],vectors,atol=2e-5,rtol=2e-5)
            np.testing.assert_allclose(actual[9],expected,atol=2e-5,rtol=2e-5)
            print('layer',layer,'ids',ids,'expert max_abs',np.max(abs(actual[:9]-vectors)),
                  'combined max_abs',np.max(abs(actual[9]-expected)))
        if covered != {(1,1),(3,4),(4,4),(7,7)}:
            raise ValueError('incomplete coverage')
