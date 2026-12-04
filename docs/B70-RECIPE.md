# Qwen4-35B-A3B-AutoRound on 2× Arc Pro B70 — build & serve recipe

Target: HOST (ubuntu-ai2) — 2× Intel Arc Pro B70, 60.7 GiB RAM, oneAPI 2026.2, SYCL/DPC++, native Xenithium build (no Docker).

Source checkpoint: `stuchapin/Qwen4-35B-A3B-AutoRound` (13 safetensors shards + `model_extra_tensors.safetensors`, `model_type: qwen4_exp`).

## 0. Toolchain

- oneAPI 2026.2 with bundled oneDNN (`scripts/install-deps.sh` installs both)
- `git`, `curl` (`apt install -y python3.14-venv g++` if missing; no pip — see §2)
- never run `scripts/bake.sh` / `start-server.sh` without sourcing `scripts/oneapi-env.sh` first (missing `libdnnl.so.3` otherwise)

## 1. Clone + build

```bash
git clone https://github.com/munikor/Xenithium.git ~/Xenithium   # our fork (carries the ports in §4)
cd ~/Xenithium
git log --oneline -1                                              # expect: our branch tip
source scripts/oneapi-env.sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER=icpx -DXEN_BUILD_SERVER=ON
cmake --build build --target xenithium-server -j
```

Build now takes ~20–30 min. `xenithium-bake` is a separate target (`cmake --build build --target xenithium-bake -j`) if a re-bake is needed.

## 2. Checkpoint prep (AutoRound, done once)

```bash
# 13-shard download (curl, already finished on .175):
# ~/models/Qwen4-35B-A3B-AutoRound/  (~78G) + model_extra_tensors.safetensors (~1.6G, MTP)
# Trunk dequant: 10 full-attention layers' q/k/v/o → trunk-bf16.safetensors (~0.55G)
#   python3 <dequant script> (stdlib only, no numpy — .175 has no pip)
# Native pack:
#   ~/Xenithium/build/xenithium-pack ... or "pack-native" in the repo (scripts/bake.sh path)
#   → native/experts-L00..L39.s4.tp2  (~16G, tp2)
```

The `.s4.tp2` files are TP2 packs (one per layer); the serve must use `XEN_Q38_TP=2`.

Split files (not shipped in this repo):
- `trunk-bf16.safetensors` — full-attention trunk (q/k/v/o bf16)
- `native/experts-L*.s4.tp2` — baked int4 g128 auto_gptq experts, 40 layers
- `model_extra_tensors.safetensors` — MTP drafter tensors (kept from source)

## 3. Serve

```bash
cd ~/Xenithium
source scripts/oneapi-env.sh
SERVE_ENV=~/Xenithium/models/qwen4-autoround.env XEN_MODEL_ENV=~/Xenithium/models/qwen4-autoround.env \
  nohup scripts/start-server.sh > /tmp/serve-autoround.log 2>&1 &
```

`models/qwen4-autoround.env` (local, gitignored):

```
XEN_MODEL=/home/user/models/Qwen4-35B-A3B-AutoRound
XEN_SERVED_NAME=qwen4-35b-a3b-autoround
XEN_HOST=0.0.0.0
XEN_PORT=8000
XEN_Q38_TP=2
XEN_SLOTS=8
XEN_CONTEXT=262144
XEN_KV=int8-v4
XEN_PREFILL_CHUNK=2048
XEN_DRAFTER=1
XEN_DRAFTER_CUT=0
XEN_STEP_ROWS=32
XEN_DRAFTER_MODEL=/home/user/models/Qwen4-35B-A3B-DFlash2
XEN_DRAFTER_INT4=0
XEN_SAMPLE_THREADS=8
XEN_PREFILL_WIRE=auto
XEN_PREFILL_ATTN=auto
```

Gotchas:
- `SERVE_ENV=...` overrides `~/Xenithium/server.env`, which sets `XEN_MODEL_ENV=swift15-autoround` — pass `XEN_MODEL_ENV=` explicitly.
- No systemd unit — `pkill -f xenithium-server` + start it again (full restart, it is a long-lived process).
- Chat answers land in `message.reasoning` (reasoning field), not `content`.

## 4. Local fork changes (what our fork adds over `ab8e45b`)

| File | Change |
|--|--|
| `src/kernels/attention/qsa.cpp` | grp-8 support: `static_assert(G == 12 \|\| G == 6 \|\| G == 8)`; `attn_kv_g<8>` dispatch; `check_heads` accepts 8 q heads/kv head and 8/card |
| `src/arch/common/dflash.cpp` | causal-block DFlash2: drop the `need(!c.causal, …)` guard; pass `cfg_.causal` into `k::df_attn(...)` |
| `tools/bake/experts.cpp` | `cmd_rtn` reads dims from config (`qwen38::Config::parse` + `mc.layers`) instead of the hard-coded Qwen3.8 default |

Served via `models/qwen4.env` pattern + `SERVE_ENV=...qwen4-autoround.env`, not the generic `server.env`.

## 5. Bench

On the bench host, BetterBench v0.6.1 (`~/betterbench-venv/bin/betterbench`):

```bash
~/betterbench-venv/bin/betterbench run \
  --endpoint http://HOST:8000/v1 \
  --model qwen4-35b-a3b-autoround --greedy
```

Results (this checkpoint, r2 — `cut=0`, `step-rows=32`):
- Combined decode ≈ **340.9 tok/s** (chat 281.9, code 359.6, json 402.1, math 461.8)
- 1/2/4/8-way: 319.8 / 492.8 / 705.3 / **912.7** aggregate tok/s (per-req 321/263/200/136)
- Prefill (med): 2000→8302, 8000→9728, 16000→9763, 32000→9648, 64000→9538 tok/s
- 133/160 runs hit max_tokens (thinking model)
