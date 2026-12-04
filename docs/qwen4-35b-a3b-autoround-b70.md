# Qwen4-35B-A3B AutoRound on 2× Arc Pro B70

A build-and-serve recipe for **Qwen4-35B-A3B** (220B-total / ~35B-active MoE, 256 experts top-8, 40 layers, 1M ctx) as an
AutoRound int4 g128 export, on a **two-card Arc Pro B70** setup at TP2. The engine is this fork — the `qwen4_exp` arch
needs the three ports listed under [Fork changes](#fork-changes) and is not in upstream `ab8e45b`.

Reference machine: 2× Intel Arc Pro B70 (32 GB each, 220 W cap), 60.7 GiB RAM, Ubuntu 26.04, oneAPI 2026.2,
native build (no Docker).

**Measured** — BetterBench 0.6.1, `--greedy`, 8 slots, 262,144 ctx, int8-v4 KV, DFlash 2 drafter (`cut=0`,
`step-rows=32`):

| Metric | Result |
| --- | --- |
| Decode, combined | **340.9 tok/s** (chat 281.9 · code 359.6 · json 402.1 · math 461.8) |
| Aggregate at 1 / 2 / 4 / 8 streams | 319.8 / 492.8 / 705.3 / **912.7** tok/s (per-request 321 / 263 / 200 / 136) |
| Prefill, median | 2K→8,302 · 8K→9,728 · 16K→9,763 · 32K→9,648 · 64K→9,538 tok/s |
| Weight footprint | ~29 GiB per card at TP2 (16 GiB experts + 0.55 GiB trunk + 1.7 GiB MTP, split across two cards) |
| Load time | ~17 s to healthy, plus warm-up |

Greedy runs a thinking model to its cap on most prompts (133/160 hit `max_tokens`), so the decode figures measure
thinking-phase throughput, not answer length.

## Weights

Pre-baked, ready to serve — no re-bake, no dequant step:

**[muni501/Qwen4-35B-A3B-AutoRound-Xenithium-B70](https://huggingface.co/muni501/Qwen4-35B-A3B-AutoRound-Xenithium-B70)** (18.9 GB)

| Path | Size | What it is |
| --- | --: | --- |
| `native/experts-L00.s4.tp2` … `L39.s4.tp2` | 16 GB | 40 baked int4 g128 (auto_gptq-packed) expert tensors, **TP2 layout** |
| `trunk-bf16.safetensors` | 545 MB | dequantized full-attention trunk: q/k/v/o for the 10 full-attention layers, BF16 |
| `model_extra_tensors.safetensors` | 1.7 GB | MTP tensors for the drafter |
| `config.json`, `quantization_config.json`, `generation_config.json`, `chat_template.jinja` | small | `model_type: qwen4_exp`; AutoRound metadata |
| tokenizer set + the three preprocessor configs | ~17 MB | for `--chat-template auto`; vision not baked yet |

Base checkpoint: [stuchapin/Qwen4-35B-A3B-AutoRound](https://huggingface.co/stuchapin/Qwen4-35B-A3B-AutoRound)
(13 safetensors shards, ~78 GB, `model_type: qwen4_exp`). The 78 GB of source shards are superseded by the baked
artifacts and are not needed to serve.

The `.s4.tp2` suffix is the TP2 pack — **the serve must use `XEN_Q38_TP=2`**; a one-card start will not load them.

## Build

```bash
git clone https://github.com/munikor/Xenithium.git ~/Xenithium   # this fork carries the ports in §Fork changes
cd ~/Xenithium
source scripts/oneapi-env.sh                                      # never skip: libdnnl.so.3 comes from here
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DCMAKE_CXX_COMPILER=icpx -DXEN_BUILD_SERVER=ON
cmake --build build --target xenithium-server -j
```

~20–30 min on 12 cores. `xenithium-bake` is a separate target (`cmake --build build --target xenithium-bake -j`) and is
only needed to re-bake.

Toolchain: oneAPI 2026.2 with its bundled oneDNN (`scripts/install-deps.sh` installs both), `git`, `curl`. The host in
this recipe has **no pip and no numpy** — every prep step below is stdlib-only Python 3.14 or a C++ tool.

## Re-baking from the source checkpoint

Skip this if you downloaded the baked pack above. Order matters: trunk dequant → expert pack.

```bash
# 1. source shards (~78 GB) + model_extra_tensors.safetensors (~1.6 GB, MTP) in ~/models/Qwen4-35B-A3B-AutoRound/
# 2. dequantize the 10 full-attention layers' q/k/v/o to bf16  ->  trunk-bf16.safetensors (~0.55 GB)
#    stdlib-only script: read the safetensors headers, dequant int4 g128 -> bf16, write one file
# 3. pack the routed experts to TP2 int4 g128                  ->  native/experts-L00..L39.s4.tp2 (~16 GB)
build/xenithium-pack ...        # or the "pack-native" path in scripts/bake.sh
```

`tools/bake/experts.cpp` had to learn to read its dimensions from the checkpoint's `config.json`
(`qwen38::Config::parse` + `mc.layers`) — it was hard-coded to the Qwen3.8 default and silently produced wrong shapes
for a 40-layer/256-expert model. That change is in this fork.

## Serve

`~/Xenithium/models/qwen4-autoround.env` (git-ignored, beside the shipped presets):

```
XEN_MODEL=/home/<user>/models/Qwen4-35B-A3B-AutoRound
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
XEN_DRAFTER_MODEL=/home/<user>/models/Qwen4-35B-A3B-DFlash2
XEN_DRAFTER_INT4=0
XEN_SAMPLE_THREADS=8
XEN_PREFILL_WIRE=auto
XEN_PREFILL_ATTN=auto
# clients that send no chat_template_kwargs get a visible answer instead of an empty `content`
XEN_THINKING_DEFAULT=off
```

```bash
cd ~/Xenithium
source scripts/oneapi-env.sh
SERVE_ENV=~/Xenithium/models/qwen4-autoround.env \
XEN_MODEL_ENV=~/Xenithium/models/qwen4-autoround.env \
  nohup scripts/start-server.sh > /tmp/serve-autoround.log 2>&1 &
```

Two things about the start line:

- `SERVE_ENV=...` overrides `./server.env`, which sets `XEN_MODEL_ENV=swift15-autoround`. Pass **both** variables, or
  the model settings file is silently ignored.
- There is no systemd unit. Restart = `pkill -f xenithium-server` and start again; it is one long-lived process that
  holds both cards.

## Verify

```bash
curl -s http://127.0.0.1:8000/v1/models | head -c 200
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b-autoround",
  "messages": [{"role":"user","content":"say ok"}],
  "max_tokens": 64,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

Three behaviours of this checkpoint that cost real debugging time:

| Behaviour | Detail |
| --- | --- |
| **The served id is the directory name** | Rename the folder and the id changes. A client pinned to `qwen4-35b-a3b-autoround` gets `The model ... does not exist` — check `/v1/models` after every rename or rebake. |
| **Tool calls arrive inside the thinking block** | This checkpoint decides to call without closing `` first: `<function=NAME><parameter=x>v</parameter></function>` lands in the reasoning stream. The fork's parser treats `<function=` as an implicit end of reasoning when the request carries tools, so calls work with thinking on **and** off. Upstream `ab8e45b` never left pass 1 here and returned `finish=stop, tool_calls=0` — that is what the parser change fixes. With no tools in the request the tag stays plain reasoning text. |
| **`content` is empty while thinking** | Fixed in this fork. `</think>` is a *special* token here (248069), and the chat detokenizer skipped specials, so the output parser never saw the tag that ends the reasoning block: every thinking-on turn returned reasoning-only, and a long one came back `finish=length` with ~5k chars of reasoning and no answer. Chat now detokenizes with specials visible (the parser drops the rest). If you run a build without that change, send `reasoning_effort: "off"` or bridge `reasoning` → `content` client-side. |
| **A plain chat client shows a blank reply** | It sends no `chat_template_kwargs`, and the template's default is thinking **on** — so the turn lands in `reasoning` and `content` stays empty. `XEN_THINKING_DEFAULT=off` fills that default server-side (an explicit `enable_thinking` / `reasoning_effort` still wins); without it, every client has to send the kwarg itself. |

`reasoning_effort` accepts `xhigh`, `high`, `low`, `off` — there is no `medium` and no `none`. `off` means thinking
off and is the one knob a chat client should send; do **not** pair `enable_thinking: false` with a real effort such as
`low`, because the checkpoint's `chat_template.jinja` raises `Conflicting thinking settings` and the request 400s.

## Bench

BetterBench 0.6.1 from another box against the endpoint:

```bash
~/betterbench-venv/bin/betterbench run \
  --endpoint http://<host>:8000/v1 \
  --model qwen4-35b-a3b-autoround --greedy \
  --note tp=2 --note kv=int8-v4 --note ctx=262144 --note drafter=dflash2
```

Or the in-tree tool, which also drives the concurrency and prefill sweeps:

```bash
build/xenithium-bench run --mode easy --set concurrency.levels=1,2,4,8
```

## Fork changes

What this fork adds over upstream `ab8e45b`:

| File | Change |
| --- | --- |
| `src/kernels/attention/qsa.cpp` | group-8 support: `static_assert(G == 12 \|\| G == 6 \|\| G == 8)`; `attn_kv_g<8>` dispatch; `check_heads` accepts 8 q heads per KV head, 8 per card |
| `src/arch/common/dflash.cpp` | causal-block DFlash 2: drop the `need(!c.causal, …)` guard; pass `cfg_.causal` into `k::df_attn(...)` |
| `tools/bake/experts.cpp` | `cmd_rtn` reads dims from `config.json` (`qwen38::Config::parse` + `mc.layers`) instead of the hard-coded Qwen3.8 defaults |

## Troubleshooting

| Symptom | Cause |
| --- | --- |
| `libdnnl.so.3: cannot open shared object file` | `scripts/oneapi-env.sh` was not sourced before `bake.sh` / `start-server.sh` |
| `The model ... does not exist` | served id ≠ the name the client sends; it follows `XEN_SERVED_NAME` / the model directory |
| Server loads the wrong model | `SERVE_ENV` set but `XEN_MODEL_ENV` not passed — `server.env` still points at `swift15-autoround` |
| Tool calls never arrive | thinking is on; send `chat_template_kwargs {"enable_thinking": false}` |
| Empty `content` in every reply | same; the answer is in `message.reasoning` |
| Expert pack refuses to load | a TP2 pack served at `XEN_Q38_TP=1`, or a `tp1` pack at 2 |

## Licence

The engine is Apache-2.0 (see [LICENSE](../LICENSE)); the weights are not part of this repository and keep the licence
of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) as carried through the AutoRound export.
Read the terms on each download page before redistributing.
