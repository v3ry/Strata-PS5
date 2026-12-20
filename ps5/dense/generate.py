"""Run the standalone Vulkan decoder. No HTTP or model server."""
from pathlib import Path
import subprocess, sys
from tokenizers import Tokenizer

build, model, tokenizer, count, prompt = sys.argv[1:]
tok = Tokenizer.from_file(tokenizer)
ids = tok.encode(prompt).ids
result = subprocess.run([str(Path(build).resolve()/'decode'), build, model, count, *map(str,ids)],
                        text=True, stdout=subprocess.PIPE, check=True)
print(result.stdout, end='')
out = [int(x.split()[1]) for x in result.stdout.splitlines() if x.startswith('token ')]
if not out:
    raise RuntimeError('no generated tokens')
print(prompt+tok.decode(out))
