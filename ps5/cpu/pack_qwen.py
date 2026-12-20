"""Stream pinned Qwen2.5 3B Instruct BF16 shards into Strata Q4."""
import hashlib, json, os, struct, sys, urllib.request
import numpy as np
url='https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/resolve/aa8e72537993ba99e69dfaafa59ed015b17504d1/'
sums=['67347b23fb4165b652eb6611f5e1f2a06dfcddba8e909df1b2b0b1857bee06c2','a40d941d0e7e0b966ad8b62bb6d6b7c88cce1299197b599d9d0a4ce59aabfc1d']
layout={}
pos=8
def add(name,r,c=0):
    global pos
    layout['model.'+name]=(pos,[r,c] if c else [r])
    pos+=r*c//32*20 if c else r*4
add('embed_tokens.weight',151936,2048)
add('norm.weight',2048)
for i in range(36):
    prefix=f'layers.{i}.'
    add(prefix+'input_layernorm.weight',2048)
    add(prefix+'post_attention_layernorm.weight',2048)
    for suffix in ['weight','bias']:
        for k,r in zip('qkv',[2048,256,256]):
            add(prefix+'self_attn.'+k+'_proj.'+suffix,r,2048 if suffix=='weight' else 0)
    add(prefix+'self_attn.o_proj.weight',2048,2048)
    for k in ['gate','up']: add(prefix+'mlp.'+k+'_proj.weight',11008,2048)
    add(prefix+'mlp.down_proj.weight',2048,11008)

def convert(dst):
    pending=layout.copy()
    with open(dst+'.part','wb') as out:
        out.write(b'SQ25Q4V1')
        for idx,expected in enumerate(sums,1):
            h=hashlib.sha256()
            with urllib.request.urlopen(url+f'model-{idx:05}-of-00002.safetensors',timeout=120) as f:
                def take(n):
                    b=f.read(n)
                    if len(b)!=n: raise EOFError(n)
                    h.update(b)
                    return b
                meta=json.loads(take(struct.unpack('<Q',take(8))[0]))
                meta.pop('__metadata__',None)
                cur=0
                for name,t in sorted(meta.items(),key=lambda x:x[1]['data_offsets'][0]):
                    off,shape=pending.pop(name)
                    a,b=t['data_offsets']
                    if a!=cur or t['dtype']!='BF16' or t['shape']!=shape or b-a!=2*np.prod(shape): raise ValueError(name,t)
                    cur=b
                    qoff=off+int(np.prod(shape))//32*4
                    while a<b:
                        n=min(b-a,4194304)
                        x=(np.frombuffer(take(n),'<u2').astype('<u4')<<16).view('<f4')
                        a+=n
                        if not np.isfinite(x).all(): raise ValueError(name)
                        out.seek(off)
                        if len(shape)==1: out.write(x.tobytes()); continue
                        x=x.reshape(-1,32)
                        s=np.max(np.abs(x),axis=1)/7
                        s[s==0]=1
                        q=(np.rint(x/s[:,None])+8).astype('u1')
                        out.write(s.tobytes()); off=out.tell()
                        out.seek(qoff); out.write((q[:,:16]|(q[:,16:]<<4)).tobytes()); qoff=out.tell()
                    print(name,len(pending),flush=True)
                if f.read(1) or h.hexdigest()!=expected: raise ValueError('shard checksum')
        if pending or out.seek(0,2)!=pos: raise ValueError('incomplete')
    os.replace(dst+'.part',dst)
if __name__=='__main__': convert(sys.argv[1])
