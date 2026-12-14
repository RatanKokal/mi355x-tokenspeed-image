"""Install vllm's pure-Python/CPU dependencies for the bench client, by name, without touching anything already installed.
vllm is installed --no-deps; its declared requirements (markers evaluated for this machine) are installed one at a time against
a constraints file that freezes every package already in the image (so ROCm torch, transformers, triton... cannot change)."""
import re, subprocess, sys
from importlib.metadata import requires
from packaging.requirements import Requirement

SKIP = re.compile(r"^(torch|torchvision|torchaudio|torchcodec|triton|xformers|flashinfer.*|nvidia-.*|nvtx|pynvvideocodec|apache-tvm-ffi|"
                  r"humming-kernels|instanttensor|quack-kernels|tilelang|tokenspeed-.*|xgrammar|fastsafetensors|ray|cupy.*|setuptools)$", re.I)
constraints = sys.argv[1]
names = sorted({Requirement(r).name for r in requires("vllm") or []
                if not Requirement(r).marker or Requirement(r).marker.evaluate({"extra": ""})})
failed = []
for n in names:
    if SKIP.match(n):
        print("skip", n); continue
    rc = subprocess.call([sys.executable, "-m", "pip", "install", "--no-cache-dir", "-c", constraints, n])
    if rc: failed.append(n)
print("failed:", failed)
