"""Compare incremental Vulkan with a full-prefix NumPy forward from source BF16."""
import json, struct, subprocess, sys
from pathlib import Path
import numpy as np

build, model, source = sys.argv[1:]
with open(source,'rb') as f:
    n, = struct.unpack('<Q', f.read(8))
    tensors = json.loads(f.read(n))
raw = np.memmap(source, mode='r', dtype='<u2', offset=8+n)
weights = {}
for name, meta in tensors.items():
    if name == '__metadata__': continue
    lo, hi = meta['data_offsets']
    weights[name[:-7]] = (raw[lo//2:hi//2].astype('<u4') << 16).view('<f4').reshape(meta['shape'])

def norm(x, w):
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True)+1e-5)*w

def forward(ids):
    t = len(ids)
    x = weights['model.embed_tokens'][ids]
    angles = np.outer(np.arange(t), 1e5**(-np.arange(32)/32)).astype('f')[:,None,:]
    c, s = np.cos(angles), np.sin(angles)
    def rope(a):
        u, v = np.split(a.reshape(t,-1,64),2,axis=-1)
        return np.concatenate([u*c-v*s,u*s+v*c],axis=-1)
    for i in range(30):
        def w(name): return weights[f'model.layers.{i}.{name}']
        y = norm(x,w('input_layernorm'))
        q,k,v = [y@w(f'self_attn.{j}_proj').T for j in 'qkv']
        q = rope(q).transpose(1,0,2)
        k = rope(k).repeat(3,axis=1).transpose(1,2,0)
        v = v.reshape(t,3,64).repeat(3,axis=1).transpose(1,0,2)
        scores = q@k/8+np.triu(np.full((t,t),-np.inf,dtype='f'),1)
        a = np.exp(scores-scores.max(-1,keepdims=True))
        z = (a/a.sum(-1,keepdims=True)@v).transpose(1,0,2).reshape(t,-1)
        x = x + z@w('self_attn.o_proj').T
        y = norm(x,w('post_attention_layernorm'))
        g = y@w('mlp.gate_proj').T
        x = x + (g/(1+np.exp(-g))*(y@w('mlp.up_proj').T))@w('mlp.down_proj').T
    return weights['model.embed_tokens']@norm(x[-1],weights['model.norm'])

ids = [6403,1980,253,655]
lines = subprocess.check_output([str(Path(build).resolve()/'decode'),build,model,'12',*map(str,ids)], text=True)
rows = [x.split() for x in lines.splitlines() if x.startswith('token ')]
if len(rows)!=12: raise RuntimeError(lines)
for _, token, _, value in rows:
    logits = forward(ids)
    best = int(logits.argmax())
    print(best, logits[best], value)
    if best != int(token) or not abs(float(logits[best])-float(value)) < .003:
        raise RuntimeError('reference mismatch')
    ids.append(best)
