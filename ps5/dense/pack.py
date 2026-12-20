"""Convert only the pinned SmolLM2 base checkpoint to the PS5 test layout."""
import hashlib, json, struct, sys
from pathlib import Path
import numpy as np
import zstandard as zstd

src, dst = map(Path, sys.argv[1:])
with src.open('rb') as f:
    if hashlib.file_digest(f, 'sha256').hexdigest() != '80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1':
        raise ValueError('expected SmolLM2-135M base, revision 93efa2f')
    f.seek(0)
    n, = struct.unpack('<Q', f.read(8))
    tensors = json.loads(f.read(n))
raw = np.memmap(src, mode='r', dtype='<u2', offset=8+n)
keys = ['model.embed_tokens', 'model.norm']
for i in range(30):
    keys.extend(f'model.layers.{i}.{name}' for name in (
        'input_layernorm', 'self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj',
        'self_attn.o_proj', 'post_attention_layernorm', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'))
manifest = zstd.ZstdCompressor().compress(json.dumps(dict(arch='ps5_smol2_f32_v1', num_physical_layers=30, tensors=keys)).encode())
if len(manifest)>4096: raise ValueError('manifest overflow')
header = bytearray(4096)
struct.pack_into('<8sIHH',header,0,b'STRATA\0\1',1,1,6)
with dst.open('xb') as f:
    f.seek(4096)
    f.write(manifest)
    f.seek(8192)
    digest = hashlib.sha256()
    for key in keys:
        t = tensors[key+'.weight']
        if t['dtype'] != 'BF16': raise ValueError(key)
        lo, hi = t['data_offsets']
        data = raw[lo//2:hi//2].astype('<u4') << 16
        digest.update(data)
        f.write(data)
    sections = [(4096,len(manifest),hashlib.sha256(manifest).digest()),(8192,f.tell()-8192,digest.digest())]
    for i, section in enumerate(sections + [(0,0,b'')]*4):
        struct.pack_into('<QQ32sI',header,16+64*i,*section,i)
    f.seek(0)
    f.write(header)
