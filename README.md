# mi355x-tokenspeed-image

Docker image for AMD Instinct MI355X (gfx950): [TokenSpeed](https://github.com/lightseekorg/tokenspeed) built from source at a pinned
commit (`aaeabd4`, 2026-12-14) on `lightseekorg/tokenspeed-runner-amd:rocm7.2.4-pytorch-2.14.0-gfx950`, plus HF CLI, AWS CLI v2 and the
benchmark scripts. Same layout/harness as `mi355x-atom-image`. No profiling in this image (yet).

Image: `ghcr.io/ratankokal/mi355x-tokenspeed:ts-aaeabd4-rocm7.2.4`

## Run
```
/opt/scripts/download_model.sh            # openai/gpt-oss-120b (MXFP4) -> /workspace/models
/opt/scripts/run_all.sh                   # ARMS="tokenspeed" by default; ARMS="tokenspeed tokenspeed_fp8kv" for both
```
Manual: `PROFILE=tokenspeed /opt/scripts/serve.sh &` then `PROFILE=tokenspeed /opt/scripts/bench.sh`, and
`python3 /opt/scripts/summarize_bench.py /workspace/results/tokenspeed_8k1k`.

## Benchmark definition (InferenceX style, identical to the ATOM image)
gpt-oss-120b, 1 GPU (TP=1), random dataset 8192 in / 1024 out, concurrency 1 4 8 16 32 64 128 256, 10 prompts per slot,
2x warmups, `--ignore-eos --temperature 0`, via `vllm bench serve`. Metrics: total tok/s/GPU, interactivity = 1000/TPOT, TTFT.
Server: prefix caching off, kvstore off, GPU mem util 0.9, `--max-num-seqs 256`, chunked prefill 8192, max len 32768.
Arms: `tokenspeed` (bf16 KV default), `tokenspeed_fp8kv` (upstream's gpt-oss recipe uses fp8 KV).

## Notes / risks to check on first run
- The bench client is `vllm==0.31.0` installed `--no-deps` in `/opt/benchvenv` (symlinked as `vllm`); build smoke test runs
  `vllm bench serve --help`. If a runtime import is missing, add it to the venv pip line in the Dockerfile.
- TokenSpeed's upstream gpt-oss recipes are TP4 and 8-GPU DP/EP Petit MegaMoE; TP=1 here is chosen to match the ATOM runs
  and is untested upstream. If it OOMs/fails, check the serve log first.
- To compare with ATOM, use identical flags in `summarize_bench.py` output (same client, same dataset, same concurrencies).
