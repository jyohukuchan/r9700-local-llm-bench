# R9700 Local LLM Benchmark — 再現手順書 (`REPRODUCE.md`)

本ディレクトリ（`repro/`）には、**AMD Radeon AI PRO R9700（32 GiB, `gfx1201`）** 上で実施した全ベンチマークを第三者が独立に再現するためのスクリプト・設定テンプレート・パッチ・評価入力トークン列（`cases.json`）をホスト非依存の形で一式同梱しています。

- [再現キット一覧ページ (`repro/index.html`)](./index.html)
- [ダッシュボードトップ (`../index.html`)](../index.html)

---

## 1. 評価プロトコル概要

### 1.1 速度ベンチマーク（Option B 統一コーディング負荷）
すべての比較エンジン（全 9 系列・8 エンジン）に対し、OpenAI 互換 `/v1/chat/completions` ストリーミング API 経由で共通クライアント（[`repro/speed_bench.py`](./speed_bench.py)）から同一プロトコルを実行します。

- **同時実行スイープ（`concurrency_sweep`）**: `c = 1, 2, 4, 8, 16`
  - **入出力長・サンプリング設定**: `pp2048 -> tg1024`（入力約 2,048 トークン、最大出力 1,024 トークン）。2026-12-17 サイクルより、投機的デコーディングの実用性能を正確に反映するため HuggingFace `Qwen/Qwen4-35B-A3B` 公式推奨 Sampling 設定を採用しています（2026-12-16 以前は Greedy `temperature = 0.0`）。
    - Thinking Mode（`enable_thinking=True`）: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`（決定論シード固定）
    - Non-thinking Mode（`ctx_sweep` および RAD・`enable_thinking=False`）: `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`（決定論シード固定）
    - API 互換マッピング: `shelf` は厳格ホワイトリストのため `repetition_penalty` を省略、`hipfire` は `repeat_penalty=1.0` を送出、`tensorfold`（HIP Qwen4 は `presence_penalty != 0` 非対応）と `yasakani` は未対応ペナルティを省略、`rad` は `presence_penalty` 適用を活かすため `repetition_penalty` を省略します。
  - **Option B の思考上限**　RAD 以外では `reasoning_effort = "high"` を指定し、1,024 トークンのうち最大 512 トークンを思考に割り当てます。
    - `shelf`　`reasoning_budget_tokens: 512`、`reasoning_close_mode: "hard"`、`answer_reserve_tokens: 512`、`presence_penalty: 0.0`
    - `llama.cpp` / `radiance` / `strata_balanced` / `strata_gsq_rco`: `reasoning_budget_tokens: 512`
    - `hipfire`: `max_think_tokens: 512`
    - `yasakani` / `tensorfold`: `thinking_budget: 512`（`yasakani` は `ignore_eos` が思考予算を無効化するため必ず `false`、`tensorfold` は `presence_penalty` 非ゼロ禁止）
    - RAD v0.77.2 は `thinking_budget` に未対応のため、同時実行と非投機（AR）の計測では RAD のみ `enable_thinking=False` を指定しました。他の系列は思考に最大 512 トークンを割り当てています。生成内容が異なるため、速度を比較する際はこの違いにご注意ください。長文計測では全系列で思考を無効にしています。 `chat_template_kwargs={"enable_thinking": false}`
  - **プロンプト多様性**: 16 種類の実装＋単体テスト課題（Python / C++20 / Rust / TypeScript）をリクエスト単位でローテーションし、固有の `request_id` を埋め込んでプリフィックスキャッシュの影響を排除します。
  - **コード出力検証ゲート**: ストリーミングチャンクを `reasoning_content`（またはインライン `<think>...</think>`）と `content` に分離集計し、本文に実コード構文が含まれることを自動検証します。
  - **反復回数**: `c = 1, 2` は各 2 回、`c = 4, 8, 16` は各 1 回の中央値。
  - **共通早期打ち切り規則（`< 10.0 tok/s/user`）**: 同時実行数 `c` を昇順に計測し、`user_decode_tps < 10.0` を下回った時点で上位の同時実行数（例: `c = 8, 16`）をスキップ（`skipped_low_user_tps: true`）します（[`repro/cutoff.py`](./cutoff.py)）。
  - **`shelf` 単一サーバー統合起動**: 実サービング条件への一致と計測安定性のため、`c = 1..16` および長文 `ctx_sweep` を単一サーバー標準起動（`--max-concurrent-requests 16 --prefill-chunk 2048 --max-num-batched-tokens 2048 --kv-cache-dtype rotg4:k4v4`。内蔵 MTP・ドラフト幅は `shelf-server` 既定に委譲）で一括計測します。
  - **投機有り `c=1` 上位 3 エンジンの非投機 (AR) 追加計測**: 全 9 系列の投機有効計測完了後、投機有り `c=1` デコード速度の上位 3 エンジンを自動選定し、同一条件（`pp2048 -> tg1024`）で投機を無効化した AR ベースラインを追加計測して別グラフに表示します。
- **長文コンテキストスイープ（`ctx_sweep`）**: `2Ki (2048)` / `16Ki (16384)` / `128Ki (131072)`、`c = 1`
  - **出力長・思考設定**: `tg = 128`、`chat_template_kwargs: {"enable_thinking": false}`（`reasoning_effort` 非付与）、Non-thinking Mode 公式推奨 Sampling（`temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`、未対応エンジンは安全に省略）で純粋なプリフィル・長文デコードスケーリングを計測します。
  - **反復回数**: `2Ki`・`16Ki` 各 2 回、`128Ki` 1 回。

### 1.2 量子化精度評価（全語彙 FP64 KLD & Top-1・PPL 完全除外）
- 参照モデル: 公式 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（固定リビジョン `849378c8db0d4537b7c6731738147378729d8920`、`bfloat16`、`attn_implementation="eager"`、`use_cache=False`）。
- 評価指標: 全語彙（`vocab_size = 248,320`）に対する **FP64 KL ダイバージェンス `KL(softmax(ref_bf16) || softmax(cand))`** および **Top-1 トークン一致率**（パープレキシティ PPL は意図的に除外）。
- 評価コーパス: 同梱の [`repro/cases.json`](./cases.json)（自作合成 8 ケース・計 20,841 トークン、SHA-256 `b2bc9f51fac0c513dddce42ffcaebc501cee4fa4e820420b19ec2d61df171827`）。
  - **Core 6（計 4,325 トークン）**: `en_prose_129` (751), `ja_prose_129` (657), `zh_tech_257` (730), `sql_code_1025` (1,555), `arithmetic_65` (55), `structured_257` (577)
  - **Long 8K（計 16,516 トークン）**: `rust_code_257` (8,256), `python_code_513` (8,260)
- **KV 量子化精度スイープ**: 各エンジンで非圧縮ベースライン（`bf16`/`f16`/`fp16`）および各量子化 KV 形式を精度専用で比較。実効 bpw は `非圧縮ビット幅 × 形式バイト数 ÷ 同一エンジンの非圧縮バイト数`（`hipfire` のみ `bf16` 指定が FP32 保存のため基準 32 bit、他は 16 bit）。
- **PLE / N-gram 量子化精度スイープ**: 各エンジンで KV 形式を固定し、対応する PLE 形式（例: `bf16`, `q8_0`, `q5_1`, `iq4_nl`, `q4`, `ple8`, `ple4`）のみを変更して KLD / Top-1 を比較。
- **BF16 ノイズフロア基準帯（無量子化 BF16 固有の不可避揺らぎ）**: `Qwen4-35B-A3B`（256 エキスパート MoE）では、重みを一切量子化しない BF16 実行でも **`0.010–0.013` nats**（20,841 位置加重、8 ケース均等 Macro **`0.018–0.024` nats**）のノイズフロアが存在します。厳密定義・層別ストリーミング再現手順・実測値は **Section 5.1** を参照してください。

---

## 2. 環境前提・共通変数

| 項目 | 測定環境 |
| --- | --- |
| GPU | AMD Radeon AI PRO R9700（32 GiB VRAM, `gfx1201`） |
| ROCm | ROCm 10.2（環境変数 `$ROCM_PATH` にインストール先を設定） |
| OS | Linux 24.04 LTS |
| Python | Python 3.11+（速度ベンチは標準ライブラリのみ。KLD 集計・BF16 参照生成には `numpy`, `torch`, `safetensors`, `transformers`, `accelerate` が必要） |

以降のコマンド例では、ホスト固有パスを避けるため以下の環境変数を使用します。

```bash
export ROCM_PATH="${ROCM_PATH:-/usr/local/rocm}"      # ご自身の ROCm 10.2 インストール先へ設定
export WORKDIR="$PWD/r9700_bench_work"                # 作業用ディレクトリ
export REPRO_DIR="$PWD/repro"                         # 本 repro/ ディレクトリ
export R9700_DEVICE="0"                               # 対象 R9700 の GPU インデックスまたは UUID
export HSA_ENABLE_SDMA=0
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "$WORKDIR"
```

---

## 3. クイックスタート（同梱 CLI）

サイトルート（`repro/` の親ディレクトリ）から外部依存なしで実行できます。

```bash
# 1. 同梱 cases.json の SHA-256 と全 8 ケース・20,841 トークンの整合性を検証（CPU のみ・標準ライブラリのみ）
PYTHONPATH=. python3 -m repro.run_bench verify-cases

# 2. 各エンジンのビルド・モデル・速度・KLD コマンドテンプレートを JSON で確認
PYTHONPATH=. python3 -m repro.run_bench print-cmd --engine shelf
PYTHONPATH=. python3 -m repro.run_bench print-cmd --engine yasakani --section speed
PYTHONPATH=. python3 -m repro.run_bench print-cmd --section section2

# 3. 起動済み OpenAI 互換サーバーに対して Option B 速度マトリクスを実行
PYTHONPATH=. python3 -m repro.run_bench speed \
  --engine shelf \
  --base-url http://127.0.0.1:18195 \
  --model qwen4-35b-a3b \
  --out "$WORKDIR/shelf_speed.json"

# 4. ローカル生成した BF16 参照 logits に対してダンプ済み logits の FP64 KLD / Top-1 を集計
PYTHONPATH=. python3 -m repro.run_bench kld \
  --bf16-dir "$WORKDIR/bf16_ref" \
  --dump-dir "$WORKDIR/shelf_dumps" \
  --format psqual \
  --out "$WORKDIR/shelf_kld.json"
```

---

## 4. 全 9 系列（8 エンジン）のリポジトリ・ビルド・モデル・起動手順

詳細な機械可読マニフェストは [`repro/engine_specs.json`](./engine_specs.json) を参照してください。

| 系列 ID | 公開リポジトリ | コミット SHA | 公開モデル（HuggingFace） | 同梱設定 / パッチ / Logits ツール |
| --- | --- | --- | --- | --- |
| `shelf` | `https://github.com/kusuriya-labs/shelf` | `c4d04e82f` | `kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8` (`--revision 4bpw`: `050b7b1e9d59` + `--revision ple-ngram4`: `1aa74eeb07a6`; `ple-ngram6` / `ple-ngram8` も選択可) | パッチなし / 標準 `shelf-bench quality --dump-prefill` |
| `llama.cpp` | `https://github.com/ggml-org/llama.cpp` | `055a5ff6d` | `unsloth/Qwen4-35B-A3B-GGUF` (`85a51187d937`) | [`tools/llama_dump_logits.cpp`](./tools/llama_dump_logits.cpp) |
| `radiance` | `https://codeberg.org/StillDeadcode/radiance` | `127f16478` | `davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4` (`f661a8896662`) | [`configs/radiance_bench.yaml`](./configs/radiance_bench.yaml), [`configs/radiance_kld.yaml`](./configs/radiance_kld.yaml), [`tools/radiance_kld_convert.py`](./tools/radiance_kld_convert.py) |
| `strata_balanced` | `https://github.com/Niko1221/Strata` | `1503ce9f3` | `strata-engine/Qwen4-35B-A3B-Strata` (`e41f36377985`) | [`configs/strata_q4lite_bench.json`](./configs/strata_q4lite_bench.json), [`configs/strata_q4lite_component.json`](./configs/strata_q4lite_component.json), [`tools/strata_q4lite_dump_logits.cpp`](./tools/strata_q4lite_dump_logits.cpp) |
| `strata_gsq_rco` | `https://github.com/Niko1221/Strata` | `1503ce9f3` | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`e16ce2d2a5dd`) + ローカル変換 3 ステップ | [`patches/strata_q4lite_iq2s_and_spec_logits.patch`](./patches/strata_q4lite_iq2s_and_spec_logits.patch), [`configs/strata_gsq_rco_bench.json`](./configs/strata_gsq_rco_bench.json) |
| `yasakani` | `https://github.com/yasakani-dev/yasakani` | `7b9bbee21` | `yasakani-dev/Qwen4-35B-A3B-YASAKANI` (`20fc66ac7e7f`) | [`tools/yasakani_dump_logits.py`](./tools/yasakani_dump_logits.py) |
| `hipfire` | `https://github.com/warpfront/hipfire` (`beta`) | `de2a5eeef` | `hipfire-models/qwen4-35b-a3b` (`93a9708c2e11`) または公式量子化コマンドでローカル生成 | [`tools/hipfire_qwen4_dump_logits.rs`](./tools/hipfire_qwen4_dump_logits.rs) |
| `tensorfold` | `https://github.com/ashhart/TensorFold` | `7a1019d38` | `TensorFold/Qwen4-35B-A3B-TFQ-4.05` (`00db803b63c0`) + `RadixArk/Qwen4-35B-A3B-Dflash2` (Apache-2.0) | [`tools/tensorfold_hip_dump_logits.zig`](./tools/tensorfold_hip_dump_logits.zig) |
| `rad` | `https://github.com/metaspartan/RAD` | `127aac0a4` | `kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8` (`--revision 4bpw` + `--revision ple-ngram4`, `shelf` と同一重み) | [`tools/rad_qwen4_dump_logits.rs`](./tools/rad_qwen4_dump_logits.rs) |

### 4.1 `shelf`
`kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8` から `--revision 4bpw`（本体 3 シャード, 18.23 GiB）と `--revision ple-ngram4`（`ngram_manifest.json` + `table_0000..0015.safetensors`, 10.10 GiB; `ple-ngram6` / `ple-ngram8` も選択可）を同一 `$MODEL_DIR` へ配置します。

```bash
# ビルド
cmake -S "$SHELF_SRC" -B "$SHELF_BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DAMDGPU_TARGETS=gfx1201 -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DSHELF_ROCM_ROOT="$ROCM_PATH" -DSHELF_BUILD_BENCHMARKS=ON -DSHELF_BUILD_TESTS=OFF -DSHELF_HIP_GRAPH=ON
cmake --build "$SHELF_BUILD" --target shelf-compute shelf-bench shelf-server-stage -j 16

# 単一サーバー起動: c=1,2,4,8,16 + ctx_sweep 一括 (prefill-chunk 2048)
ROCR_VISIBLE_DEVICES="$R9700_DEVICE" HSA_ENABLE_SDMA=0 LD_LIBRARY_PATH="$SHELF_BUILD:$ROCM_PATH/lib" \
  python3 "$SHELF_BUILD/shelf-server" --model-dir "$MODEL_DIR" --compute "$SHELF_BUILD/shelf-compute" \
  --model qwen4-35b-a3b --host 127.0.0.1 --port 18195 --device 0 \
  --max-concurrent-requests 16 --max-seq-len 131072 --max-num-batched-tokens 2048 --prefill-chunk 2048 \
  --prefix-cache 0 --kv-cache-dtype rotg4:k4v4
# 別端末で実行:
PYTHONPATH=. python3 -m repro.run_bench speed --engine shelf --base-url http://127.0.0.1:18195 \
  --concurrency 1,2,4,8,16 --contexts 2048,16384,131072 --max-concurrency 16 --out "$WORKDIR/shelf_speed.json"
```

### 4.2 `llama.cpp`
```bash
cmake -S "$LLAMA_SRC" -B "$LLAMA_SRC/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DGGML_HIP_ROCWMMA_FATTN=ON -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$LLAMA_SRC/build" --target llama-server llama-bench llama -j 16
g++ -O3 -std=c++17 -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" -I"$LLAMA_SRC/common" \
  "$REPRO_DIR/tools/llama_dump_logits.cpp" -L"$LLAMA_SRC/build/bin" -Wl,-rpath,"$LLAMA_SRC/build/bin" \
  -lllama-common -lllama -lggml -lggml-base -lpthread -o "$LLAMA_SRC/build/bin/llama_dump_logits"

# 速度サーバー
ROCR_VISIBLE_DEVICES="$R9700_DEVICE" HSA_ENABLE_SDMA=0 LD_LIBRARY_PATH="$LLAMA_SRC/build/bin:$ROCM_PATH/lib" \
  "$LLAMA_SRC/build/bin/llama-server" --model "$LLAMA_MODEL_GGUF" --load-mode mmap --lazy-mode on \
  -ot per_layer_token_embd=CPU --spec-type draft-mtp --spec-draft-n-max 2 -fa on -ngl 99 \
  -ctk q8_0 -ctv q8_0 -c 131072 -np 16 -kvu --host 127.0.0.1 --port 18191
```

### 4.3 `radiance`
```bash
cmake -S "$RADIANCE_SRC" -B "$RADIANCE_SRC/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DRAD_BUILD_TESTS=OFF -DRAD_GPU_TARGETS=gfx1201 -DAMDGPU_TARGETS=gfx1201 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++"
cmake --build "$RADIANCE_SRC/build" --target radiance libr4d libgeneric libquant libref libavx -j 16
mkdir -p "$RADIANCE_SRC/build/radiance_home/architectures"
"$ROCM_PATH/llvm/bin/clang++" -O3 -DNDEBUG -std=gnu++20 -fPIC -shared \
  -Wno-c99-extensions -Wno-gnu-compound-literal-initializer -Wno-unused-parameter -Wno-missing-field-initializers \
  -DRAD_DEFAULT_HOME="\"$RADIANCE_SRC/build/radiance_home\"" -I"$RADIANCE_SRC/abi" -I"$RADIANCE_SRC/build/rad_include" \
  "$RADIANCE_SRC/arch/qwen4exp_fp8/qwen4exp_fp8.cpp" \
  -o "$RADIANCE_SRC/build/radiance_home/architectures/qwen4exp_fp8.so"

# 設定展開と速度サーバー起動
export RADIANCE_HOME="$RADIANCE_SRC/build/radiance_home"
export RADIANCE_MODEL_RAD="$MODEL_DIR/qwen4-35b-a3b-iq4r-v4.rad"
envsubst < "$REPRO_DIR/configs/radiance_bench.yaml" > "$WORKDIR/radiance_bench.yaml"
ROCR_VISIBLE_DEVICES="$R9700_DEVICE" HSA_ENABLE_SDMA=0 \
  "$RADIANCE_SRC/build/bin/radiance" --config "$WORKDIR/radiance_bench.yaml"
```

### 4.4 `strata_balanced`（`strata-q4-lite`）
ソースビルドの `strata-q4-lite` で `--parallel 16` を `server.py` から透過させるため、同梱の無署名マニフェスト [`configs/strata_q4lite_component.json`](./configs/strata_q4lite_component.json) を `STRATA_COMPONENTS_DIR` 配下へ配置します。

```bash
cmake -G Ninja -S "$STRATA_SRC/engine/src/q4lite" -B "$STRATA_SRC/build-hip-q4lite" \
  -DCMAKE_BUILD_TYPE=Release -DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH=gfx1201 \
  -DQ4LITE_VENDORED_ZSTD=ON -DCMAKE_CXX_FLAGS=-DSTRATA_GGUF_MAIN_DISABLED=1 \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++"
cmake --build "$STRATA_SRC/build-hip-q4lite" --target strata-q4-lite -j 16

# Logits 抽出ツールビルド（repro/tools/strata_q4lite_dump_logits.cpp）
g++ -O3 -DNDEBUG -std=gnu++20 -DSTRATA_GGUF_MAIN_DISABLED=1 -DQ4LITE_VERSION=\"0.1.75.2\" \
  -DSTRATA_GDN_PAIR_GROUPED=1 -DSTRATA_KV_FP8=1 -DSTRATA_USE_HIP=1 -DSTRATA_VERIFY_MAX_T=16 \
  -DSTRATA_WITH_LOOP=1 -DSTRATA_WMMA_GFX11=1 -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 \
  -include "$STRATA_SRC/engine/include/strata/hip_compat/cuda_runtime.h" \
  -I"$STRATA_SRC/build-hip-q4lite/strata_geometry" -I"$STRATA_SRC/engine/include" \
  -I"$STRATA_SRC/engine/src/q4lite" -I"$STRATA_SRC/engine/src/ling32" \
  -I"$STRATA_SRC/engine/include/strata/hip_compat" -isystem "$ROCM_PATH/include" \
  -c "$REPRO_DIR/tools/strata_q4lite_dump_logits.cpp" -o "$STRATA_SRC/build-hip-q4lite/strata_q4lite_dump_logits.o"
"$ROCM_PATH/llvm/bin/clang++" -O3 -DNDEBUG --rocm-path="$ROCM_PATH" --hip-link --offload-arch=gfx1201 \
  "$STRATA_SRC/build-hip-q4lite/strata_q4lite_dump_logits.o" "$STRATA_SRC/build-hip-q4lite/libq4lite_gpu.a" \
  "$STRATA_SRC/build-hip-q4lite/libq4lite_core.a" "$STRATA_SRC/build-hip-q4lite/libstrata_zstd_dec.a" \
  -L"$ROCM_PATH/lib" -Wl,-rpath,"$ROCM_PATH/lib" -lamdhip64 -lpthread -ldl -lstdc++ -lm \
  -o "$STRATA_SRC/build-hip-q4lite/strata_q4lite_dump_logits"

# 無署名コンポーネントマニフェスト配置＋サーバー起動
export STRATA_COMPONENTS_DIR="$WORKDIR/strata_components"
mkdir -p "$STRATA_COMPONENTS_DIR/shapes/q4_lite/engine/0.1.75-linux-hip"
cp "$REPRO_DIR/configs/strata_q4lite_component.json" \
   "$STRATA_COMPONENTS_DIR/shapes/q4_lite/engine/0.1.75-linux-hip/engine-component.json"
envsubst < "$REPRO_DIR/configs/strata_q4lite_bench.json" > "$WORKDIR/strata_q4lite_bench.json"
ROCR_VISIBLE_DEVICES="$R9700_DEVICE" HSA_ENABLE_SDMA=0 PYTHONPATH="$STRATA_SRC/terminal" \
  STRATA_COMPONENTS_DIR="$STRATA_COMPONENTS_DIR" \
  python3 "$STRATA_SRC/terminal/serve/server.py" --engine strata --config "$WORKDIR/strata_q4lite_bench.json" \
  --host 127.0.0.1 --port 18193
```

### 4.5 `strata_gsq_rco`（`GSQ-RCO IQ3_S`）
同梱パッチ [`patches/strata_q4lite_iq2s_and_spec_logits.patch`](./patches/strata_q4lite_iq2s_and_spec_logits.patch) を適用してからビルドします（`--spec-oracle`/`--spec-follow` 経路での `--dump-logits` 書き出しを有効化。旧版の `IQ2_S` フォーマット `X(22)` 定義は上流 `7f7dda380` 以降で取り込み済み）。

```bash
git -C "$STRATA_SRC" apply "$REPRO_DIR/patches/strata_q4lite_iq2s_and_spec_logits.patch"
cmake -S "$STRATA_SRC/engine" -B "$STRATA_SRC/build-hip" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=OFF -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++"
cmake --build "$STRATA_SRC/build-hip" --target strata -j 16

# CPU 専用 3 ステップ変換
python3 "$STRATA_SRC/terminal/tools/qwen4_split_gguf.py" \
  --gguf "$MODEL_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf" \
  --out "$MODEL_DIR/qwen4-35b-a3b-gsq-rco-trunk40.gguf"
python3 "$STRATA_SRC/terminal/tools/iq_pack.py" \
  --gguf "$MODEL_DIR/qwen4-35b-a3b-gsq-rco-trunk40.gguf" \
  --out "$MODEL_DIR/pack-trunk40" --compat-bf16
python3 "$STRATA_SRC/terminal/tools/make_profile.py" --no-base --n-layer 40 --n-expert 256 \
  --out "$MODEL_DIR/expert-profile.bin"

# 速度サーバー起動
envsubst < "$REPRO_DIR/configs/strata_gsq_rco_bench.json" > "$WORKDIR/strata_gsq_rco_bench.json"
ROCR_VISIBLE_DEVICES="$R9700_DEVICE" HSA_ENABLE_SDMA=0 STRATA_NO_ARENA_THP=1 \
  PYTHONPATH="$STRATA_SRC/terminal" python3 "$STRATA_SRC/terminal/serve/server.py" \
  --engine strata --config "$WORKDIR/strata_gsq_rco_bench.json" --host 127.0.0.1 --port 18197
```

### 4.6 `yasakani`（OpenAI HTTP + DFlash2）
速度計測は `python3 -m yasakani serve` による OpenAI 互換 HTTP サーバー（DFlash2 有効・`rotg4` KV・`fp8_pinned` PLE・`c = 1` 専用）で統一プロトコルを実行します。Python 環境には `numpy` と `tiktoken` が必要です。

```bash
cmake -S "$YASAKANI_SRC" -B "$YASAKANI_SRC/build_hip" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DYSKN_HIP=ON -DROCM_ROOT="$ROCM_PATH" -DYSKN_HIP_ARCHITECTURES=gfx1201 \
  -DYSKN_WITH_QWEN4=ON -DYSKN_QWEN4_CLI=ON -DCMAKE_PREFIX_PATH="$ROCM_PATH"
cmake --build "$YASAKANI_SRC/build_hip" --target qwen4_cli yskn_qwen4 yskn -j 16

# OpenAI 互換サーバー起動（DFlash2 有効）
ROCR_VISIBLE_DEVICES="$R9700_DEVICE" HSA_ENABLE_SDMA=0 \
  PYTHONPATH="$YASAKANI_SRC/python" \
  LD_LIBRARY_PATH="$YASAKANI_SRC/build_hip/bin:$ROCM_PATH/lib" \
  YASAKANI_QWEN4_DLL="$YASAKANI_SRC/build_hip/bin/libyskn_qwen4.so" \
  python3 -m yasakani serve \
    --model-dir "$YASAKANI_MODEL_DIR" \
    --dll "$YASAKANI_SRC/build_hip/bin/libyskn_qwen4.so" \
    --dflash2 "$YASAKANI_MODEL_DIR/q4_dflash2_q8.yskn" \
    --draft on --kv-mode rotg4 --ple-mode fp8_pinned \
    --max-ctx 131072 --prefix-cache-mb 0 --host 127.0.0.1 --port 18194

# 別端末で Option B 速度計測（c=1 専用・--model にはモデルディレクトリ名を指定）
PYTHONPATH=. python3 -m repro.run_bench speed \
  --engine yasakani --base-url http://127.0.0.1:18194 \
  --model "$(basename "$YASAKANI_MODEL_DIR")" --out "$WORKDIR/yasakani_speed.json"
```

### 4.7 `hipfire`（`beta` ブランチ）
単一 R9700 上で連続バッチングを有効化するため `HIPFIRE_SERVE_VMM_BATCH=1` が必須です。32 GiB VRAM 内に全 routed expert を常駐させるため `--continuous-batch-size 8` を指定します。

```bash
cp "$REPRO_DIR/tools/hipfire_qwen4_dump_logits.rs" \
   "$HIPFIRE_SRC/crates/hipfire-arch-qwen4/examples/qwen4_dump_logits.rs"
(cd "$HIPFIRE_SRC" && ROCR_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" cargo build --release --locked \
  -p hipfire-cli -p hipfire-daemon -p hipfire-quantize -p hipfire-arch-qwen4 \
  --features hipfire-arch-qwen4/lab --example qwen4_kld --example qwen4_dump_logits --bins)

# 速度サーバー起動
ROCR_VISIBLE_DEVICES="$R9700_DEVICE" HSA_ENABLE_SDMA=0 \
  HIPFIRE_HOME="$WORKDIR/hipfire_home" \
  HIPFIRE_DAEMON_BIN="$HIPFIRE_SRC/target/release/daemon" \
  HIPFIRE_KV_MODE=fp8 HIPFIRE_REPLAY_BACKEND=hip HIPFIRE_SERVE_VMM_BATCH=1 \
  "$HIPFIRE_SRC/target/release/hipfire" serve 127.0.0.1:18196 \
  --model "$HIPFIRE_MODEL_HFQ" --kv-mode fp8 --max-seq 131072 --spec auto --continuous-batch-size 8
```

TensorFold と RAD では、同時実行と長文でサーバーを切り替えます。まず同時実行用のサーバーに対して `--contexts none` を指定します。次にサーバーを停止し、`print-cmd --section speed` の `ctx_sweep` にあるコマンドで起動し直して `--concurrency none` を指定します。

### 4.8 `tensorfold`（TFQ v6 + Zig 0.17.0 ネイティブ HIP）
各ソースディレクトリと作業ディレクトリは絶対パスで指定してください。`QWEN4_TOK_DIR` は Qwen4 の `tokenizer.json` と `chat_template.jinja` があるディレクトリです。

Zig 0.17.0 固定ビルド（`HSA_OVERRIDE_GFX_VERSION` 未設定必須）。HIP 側 KV キャッシュは BF16 固定かつストリームあたり DeltaNet バッファが大きいため、`concurrency_sweep`（`--context 3456 --parallel 16`、最大プロンプト + 1024 出力を収容しつつ 32 GiB R9700 の DFlash2 併用 16 並列枠に収まる最大窓）と `ctx_sweep`（`--context 131072 --parallel 1`）を 2 プロファイル分離起動します。

```bash
(cd "$TENSORFOLD_SRC" && unset HSA_OVERRIDE_GFX_VERSION && ROCR_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" \
  zig build -Dgpu=gfx1201 -Dhipcc="$ROCM_PATH/bin/hipcc")
mkdir -p "$TENSORFOLD_SRC/zig-out/native-hip/share/tensorfold/tokenizers/qwen4-ultra" && cp "$QWEN4_TOK_DIR/tokenizer.json" "$QWEN4_TOK_DIR/chat_template.jinja" "$TENSORFOLD_SRC/zig-out/native-hip/share/tensorfold/tokenizers/qwen4-ultra/"
(set -eo pipefail; unset HSA_OVERRIDE_GFX_VERSION; export ROCR_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES=""; src=$(mktemp -d); trap 'rm -rf -- "$src"' EXIT; git -C "$TENSORFOLD_SRC" archive HEAD | tar -x -C "$src"; cd "$src"; cp "$REPRO_DIR/tools/tensorfold_hip_dump_logits.zig" zig/tests/flashnext_hip/main.zig; zig build tf-flashnext-hip-test -Dhip=true -Dhip-arch=gfx1201 -Dhipcc="$ROCM_PATH/bin/hipcc" -Doptimize=ReleaseFast; cp zig-out/bin/tf-flashnext-hip-test "$TENSORFOLD_SRC/zig-out/native-hip/bin/tensorfold_hip_dump_logits")

# 速度サーバー起動（concurrency_sweep: c=1..16, ctx=3456）
unset HSA_OVERRIDE_GFX_VERSION
ROCR_VISIBLE_DEVICES="$R9700_DEVICE" HSA_ENABLE_SDMA=0 \
  LD_LIBRARY_PATH="$ROCM_PATH/lib" \
  TENSORFOLD_HIP="$ROCM_PATH/lib/libamdhip64.so" \
  TENSORFOLD_MEMORY_RESERVE_GIB=0.5 \
  "$TENSORFOLD_SRC/zig-out/native-hip/bin/tensorfold-native" serve "$TENSORFOLD_MODEL_DIR" \
  --host 127.0.0.1 --port 18198 --name qwen4-35b-a3b --device 0 \
  --context 3456 --parallel 16 --prompt-cache-gib 0 --checkpoint-slots 0 \
  --no-update-check --drafter "$DRAFT_QWEN4_DF2"
```

### 4.9 `rad`（metaspartan/RAD + EXL3-INT8）
`shelf` と完全に同一の `kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8`（`4bpw` + `ple-ngram4`）重みをゼロコピーで利用します。HC / PLE 線形層の精度劣化を防ぐため `--q8` + `RAD_HC_Q8=1` を有効化し、投機デコードは実測最速の DFlash2（`--dflash2 "$DRAFT_QWEN4_DF2"`、ロード時 `Q8_0` 自動量子化）を使用します。静的スロット KV の 32 GiB VRAM 制約に対応するため `concurrency_sweep`（`--ctx 4096 --max-seqs 16`）と `ctx_sweep`（`--ctx 135168 --max-seqs 1`）を分離起動し、`RAD_PREFIX_CACHE=0`・`RAD_MFLASHKV=0`・`RAD_SUFFIX_CORPUS_TOKENS=0` でクロスリクエストリークを防止します。

```bash
(cd "$RAD_SRC" && ROCR_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCM_PATH="$ROCM_PATH" RAD_ARCH=gfx1201 RAD_JOBS=16 bash kernels/rocm/build.sh)
(set -eo pipefail; unset HSA_OVERRIDE_GFX_VERSION; export ROCR_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES=""; src=$(mktemp -d); trap 'rm -rf -- "$src"' EXIT; git -C "$RAD_SRC" archive HEAD | tar -x -C "$src"; cd "$src"; cp "$RAD_SRC/kernels/rocm/librad_ops.so" kernels/rocm/; cp "$REPRO_DIR/tools/rad_qwen4_dump_logits.rs" crates/rad-core/examples/; CARGO_TARGET_DIR="$RAD_SRC/target" ROCM_PATH="$ROCM_PATH" RAD_BACKEND=rocm RUSTFLAGS="-C link-arg=-Wl,-rpath,$ROCM_PATH/lib" cargo build --release --locked -p rad-serve --bin rad -p rad-core --example rad_qwen4_dump_logits -j 16)
unset HSA_OVERRIDE_GFX_VERSION

# 速度サーバー起動（concurrency_sweep: c=1..16, ctx=4096）
ROCR_VISIBLE_DEVICES="$R9700_DEVICE" HSA_ENABLE_SDMA=0 \
  LD_LIBRARY_PATH="$RAD_SRC/kernels/rocm:$ROCM_PATH/lib" \
  RAD_PREFIX_CACHE=0 RAD_MFLASHKV=0 RAD_SUFFIX_CORPUS_TOKENS=0 RAD_HC_Q8=1 \
  "$RAD_SRC/target/release/rad" serve -m "$MODEL_DIR" --model-name qwen4-35b-a3b \
  --port 18199 --gpus 0 --no-vision --no-mflashkv --q8 --kv-cache tq4 --ctx 4096 --max-seqs 16 \
  --dflash2 "$DRAFT_QWEN4_DF2"
```

---

## 5. BF16 参照 Logits 生成と KLD / KV / PLE 精度スイープ

9.64 GiB の `logits.safetensors` は静的サイト上限を超えるため同梱していません。80 GiB 級 GPU 1 枚（自動 PLE CPU オフロード対応）またはマルチ GPU 環境で、同梱の [`repro/generate_bf16_ref.py`](./generate_bf16_ref.py) から決定論的に生成できます。

```bash
python3 repro/generate_bf16_ref.py \
  --model-id Qwen/Qwen4-35B-A3B \
  --revision 849378c8db0d4537b7c6731738147378729d8920 \
  --cases-file repro/cases.json \
  --out-dir "$WORKDIR/bf16_ref"
```

生成された `manifest.json` の `cases_sha256`・各ケースの `token_count`・`input_token_ids_sha256`・`next_token_top1_accuracy` は [`repro/expected_bf16_ref_meta.json`](./expected_bf16_ref_meta.json) と照合できます。

各エンジンでの Logits 抽出および KV / PLE 精度スイープコマンド一覧は `PYTHONPATH=. python3 -m repro.run_bench print-cmd --section kld` で確認でき、抽出済みディレクトリに対して以下で FP64 KLD / Top-1 を集計します:

- `shelf`: `--format psqual`（`SHELF_QWEN4_35B_MEGAKERNEL=1`・KV スイープ: `bf16`, `fp8`, `rotg4:k5v4`, `rotg4:k4v4`）
- `llama.cpp`: `--format raw_f32`（KV スイープ: `f16`, `q8_0`, `q4_0`, `iq4_nl` / PLE スイープ: `bf16`, `q8_0`, `q5_1`, `iq4_nl`）
- `radiance`: 事前に `python3 repro/tools/radiance_kld_convert.py` で `radiance-kld-1` を生成し、`radiance --config radiance_kld.yaml` 実行後に `--format radiance_kld_out --radiance-ref-json ...`（KV スイープ: `bf16`, `i8`, `i6r`, `i4r`）
- `strata_balanced`: `--format strata_bin`（KV スイープ: `fp16`, `int8`, `k8v4`, `q4_0` / PLE スイープ: `q8_0`, `q4`）
- `strata_gsq_rco`: `--format strata_bin`（KV スイープ: `fp16`, `int8`, `fp8`, `k8v4`, `q4_0`）
- `yasakani`: `--format raw_f32 --dump-manifest "$OUT_DIR/yasakani_dump_manifest.json"`（KV スイープ: `bf16`, `rotg4` / PLE スイープ: `ple8`, `ple4`。精度測定時はドラフト非ロード）
- `hipfire`: `--format raw_f32 --dump-manifest "$OUT_DIR/dump_manifest.json"`（KV スイープ: `bf16`, `fp8`, `q8`）
- `tensorfold`: `--format raw_f32`（[`tools/tensorfold_hip_dump_logits.zig`](./tools/tensorfold_hip_dump_logits.zig)、KV: `bf16` 固定）
- `rad`: `--format raw_f32 --dump-manifest "$OUT_DIR/dump_manifest.json"`（[`tools/rad_qwen4_dump_logits.rs`](./tools/rad_qwen4_dump_logits.rs)、`RAD_SCREEN_LM_HEAD=0`、KV スイープ: `f16`, `tq4`, `tq3`）

PLE は TensorFold では `fp8`、RAD では `ngram4` に固定します。TensorFold 用の TSV は次の手順で作成します。

```bash
export OUT_DIR="$WORKDIR/tensorfold_logits"
mkdir -p "$OUT_DIR"
export CASES_TSV="$OUT_DIR/cases.tsv"
python3 - "$REPRO_DIR/cases.json" "$OUT_DIR" > "$CASES_TSV" <<'PYTHON'
import json, sys
from pathlib import Path
for case in json.loads(Path(sys.argv[1]).read_text())["cases"]:
    print(case["id"], Path(sys.argv[2]) / (case["id"] + ".f32"), ",".join(map(str, case["token_ids"])), sep="\t")
PYTHON
```

### 5.1 BF16 ノイズフロア計測（モデル非依存・層別ストリーミング法）

量子化モデルの KLD 値を正しく解釈するため、モデル系統・推論エンジンに依存しない **2 指標（Dual-Anchor）BF16 ノイズフロア** を定義しています。同梱の [`repro/measure_bf16_noise_floor.py`](./measure_bf16_noise_floor.py) により、単一 32 GiB GPU 上で再現可能です。

- **① BF16 精度フロア（`kld_floor_bf16_vs_fp32`）**: `KL(FP32_strict || BF16_full_eager)`（`allow_tf32=False`, `float32_matmul_precision="highest"`）。BF16 重み・演算そのものが厳密 FP32 に対して持つ本質的丸め誤差を表します（短文 `L <= 256` でも 0 に潰れずチャンク長非依存）。
- **② BF16 実装／演算順序フロア（`kld_floor_bf16_impl`）**: `KL(BF16_full_eager || BF16_chunk256)`（チャンク prefill 順序差）および `KL(BF16_full_eager || BF16_full_sdpa)`（Attention カーネル実装差、さらに ROCm/PyTorch 世代差）。重み無量子化・同一 BF16 型のまま実装・実行順序を変えただけで避けられない揺らぎを表します。
- **層別ストリーミング設計（180B/200B+ スケール対応）**: `embed_tokens` と評価コーパス参照行のみ事前集約したコンパクト PLE / N-gram テーブル（40.96 GiB → 39.5 MiB）を読み込んだ後、デコーダ層 `l = 0 .. L-1` を 1 層ずつ BF16 でロードして全 BF16 バリアントを実行し、同一層を厳密 FP32 へキャストして `FP32_strict` を実行・解放します。ピーク VRAM は `< 12 GiB` に収まるため、1× 32 GiB GPU だけで 35B から 180B/200B+ 級モデルまで同一定義・同一コードで適用できます。

```bash
ROCR_VISIBLE_DEVICES="$R9700_DEVICE" HSA_ENABLE_SDMA=0   python3 repro/measure_bf16_noise_floor.py     --model-dir "$QWEN4_BF16_DIR"     --ref-dir "$WORKDIR/bf16_ref"     --vocab-file "$WORKDIR/vocab-v1.json"     --output "$WORKDIR/bf16_noise_floor.json"
```

#### `Qwen/Qwen4-35B-A3B`（rev `849378c`）実測リファレンス（8 ケース・20,841 位置、有効語彙 `248,077`、FP64、`T = 1.0`）

| 指標 / 比較ペア | 加重平均 KLD (nats) | 8 ケース Macro KLD | Top-1 一致率 | 補足（40 層 MoE top-8 ルータ反転等） |
| --- | ---: | ---: | ---: | --- |
| **① `FP32_strict` vs `BF16_full_eager`** | **0.01253** | 0.02333 | 97.10% | 40 層平均ルータ反転 **49.9%**（L0 `33.6%`・最大 `70.5%` @ L34） |
| `FP32_strict` vs `BF16_existing_ref` | **0.01306** | 0.02415 | 97.12% | 保存済み公式 BF16 参照対比 |
| **② `BF16_full_eager` vs `BF16_chunk256`** | **0.01061** | 0.01861 | 97.48% | 40 層平均ルータ反転 **42.0%**（`L <= 256` は厳密 `0.000000` / `100.00%`） |
| **② `BF16_full_eager` vs `BF16_full_sdpa`** | **0.00963** | 0.01794 | 97.48% | 40 層平均ルータ反転 **39.3%**（L0–L2 は `0.00%`、L3 QSA 以降で増幅） |
| `BF16_existing_ref` vs `BF16_full_eager` | **0.01086** | 0.02043 | 97.40% | ROCm / PyTorch バージョン差のみによる BF16 揺らぎ |
| **BF16 ノイズフロア帯（総括）** | **0.010–0.013** | **0.018–0.024** | **97.1–97.5%** | 健全性検証: FP32 ロジットの BF16 丸め単体は `0.000097`（`99.46%`） |

---

## 6. Section 2（構成別スループット: R9700 1× / 2× / 4×）の再現

現行の対象は Qwen4-35B-A3B（1 枚、2 枚）、Mistral 5 Nano（2 枚）、Qwen3.8-Flash-Next（4 枚）です。shelf の Mistral 5 は TP=2 DCP、llama.cpp は層分割 1:1 です。

### 6.1 公開モデル対応表（HuggingFace）
| 環境変数 | HuggingFace リポジトリ |
| --- | --- |
| `$MODEL_QWEN4_35B` | `kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8` (`--revision 4bpw` + `--revision ple-ngram4`、同一ディレクトリへ配置; `ple-ngram6` / `ple-ngram8` も選択可) |
| `$DRAFT_QWEN4_DF2` | `RadixArk/Qwen4-35B-A3B-Dflash2` のライセンスは `Apache-2.0` です（2026 年 12 月 7 日確認）。重みは配布元から取得し、必要に応じて手元で量子化してください。 |
| `$MODEL_MISTRAL5_NANO_EXL3` | `kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8` (`--revision 3.25bpw`、帰属表記: `2026 - Mistral`、Mistral 5 Ecosystem Open-Weight License) |
| `$MODEL_MISTRAL5_NANO_MXFP4` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (公式 MXFP4+BF16 重み、帰属表記: `2026 - Mistral`、Mistral 5 Ecosystem Open-Weight License) |
| `$MODEL_QWEN38_FLASH_NEXT` | `kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8` (`--revision 4bpw` + `--revision ple-ngram4`；4× R9700 では TP=4, EP=1 永続 Megakernel 構成を評価) |
| `$MODEL_MISTRAL5_NANO_GGUF` | llama.cpp `b4db4ebf88` · `convert_hf_to_gguf.py --mistral-format --outtype q8_0` · MXFP4 + Q8_0 + MTP |

### 6.2 過去の Hy4-Flash 構成（2026-12-19 まで）

| 環境変数 | 配布元 |
| --- | --- |
| `$MODEL_HY4_FLASH` / `$ENGRAM_HY4` | `kusuriya-labs/Hy4-flash-EXL3-INT8` (`--revision 4bpw` / `--revision engram-ngram4`、別 `--engram-dir`) |
| `$DFLY2_HY4` | `kusuriya-labs/Hy4-flash-EXL3-INT8` (`--revision dfly-4bpw`、別 `--dfly-dir`) |

#### `Hy4-Flash` 4× R9700 Placement JSON 生成
`kusuriya-labs/shelf` 同梱の `tools/hy4_flash/placement.py` で生成します。

```bash
# TP4 / EP1 (owners-tp4.json)
python3 "$SHELF_SRC/tools/hy4_flash/placement.py" \
  --model "$MODEL_HY4_FLASH" --draft "$DFLY2_HY4" \
  --tensor-parallel 4 --capacity 32 32 32 32 \
  --tokens 4096 --max-concurrent-requests 16 --output owners-tp4.json
```

### 6.3 `--serve-stdio` JSONL プロトコルおよび OpenAI 互換での再現
- `shelf-compute --serve-stdio`（および `shelf-compute mistral5 serve`）は標準入力から 1 行 1 JSON の要求を受け取り、ストリーミング結果を標準出力へ返します。Mistral 5 Nano の `shelf-compute mistral5 serve` は既定で内蔵 MTP（K=3 + Unified Dyn-K）・DCP・FP8 KV+DSA を有効化します（AR 比較時のみ `--mtp-drafts 0` を付与）。
- HTTP 経由で簡便に再現したい場合は、同一フラグを `shelf-server --compute ./build/shelf-compute ...` に渡して OpenAI 互換サーバーを起動し、`PYTHONPATH=. python3 -m repro.run_bench speed --engine shelf --base-url ...` で計測できます。

---

## 7. Section 3（KV キャッシュ階層化）および Section 4（マルチターン・エージェント負荷）

- **ビルドフラグ**（`kusuriya-labs/shelf` の `docs/user/build.md` 準拠）:
  - `-DSHELF_ENABLE_KV_TIER=ON -DSHELF_KV_TIER_DIR="$KV_TIER_DIR" -DSHELF_BUILD_BENCHMARKS=ON`
- **共通実行条件**:
  - 実行バイナリ: `shelf-bench kv-tier` / `shelf-bench multi-turn`
  - KV 形式: `--kv-cache-dtype rotg4:k4v4:s0`
  - L3 I/O バックエンド: ベアメタル環境ではネイティブ `io_uring` 非同期ダイレクト I/O（`io_uring` 非対応環境では `O_DIRECT` 同期 I/O へ自動フォールバック）
  - 階層上限: `--l1-checkpoints 4` / `--l2-mib 2048`（Host RAM） / `--l3-mib 8192`（高速 NVMe SSD、キャッシュ先 `--l3-dir "$WORKDIR/kv_tier_l3"`）
同期 I/O を使う環境では、リングを作成せずに同期読み書きを実行できる `kv-tier` ライブラリが必要です。

- **Section 3（KV 階層化: `shelf-bench kv-tier`）**: 共通プリフィックス `16Ki` / `128Ki` + 新規 128 トークンに対し、Cold（再計算）・L1 VRAM・L2 RAM・L3 NVMe SSD の TTFT・実効 Prefill・復元帯域・出力パリティを比較。
- **Section 4（マルチターン・エージェント負荷: `shelf-bench multi-turn`）**: `12 sessions × 8 turns`、セッションごとの初期プリフィックス `16Ki`、各ターン入力 128 / 生成 128 トークン、同時実行 `c = 4`、`--prefix-cache-policy geometric`、L1 チェックポイント 4 枠、L2 = 2048 MiB、L3 = 8192 MiB の 4 モード（`cache_off`, `l1_only`, `l1_l2_ram`, `l1_l2_l3_ssd`）で比較。`shelf-bench multi-turn --help` が `--mtp` に対応しているビルドでは自動的に `--mtp`（ドラフト幅はモデル既定）を付与し、未対応ビルドでは従来 AR へ自動フォールバックします。

```bash
# Section 3: KV キャッシュ階層化
ROCR_VISIBLE_DEVICES="$R9700_DEVICE" HSA_ENABLE_SDMA=0 \
  "$SHELF_BUILD/shelf-bench" kv-tier \
  --model-dir "$MODEL_QWEN4_35B" \
  --prompt-corpus "$PROMPT_CORPUS" --suffix-corpus "$SUFFIX_CORPUS" \
  --out "$WORKDIR/kv_tier.json" \
  --contexts 16384,131072 --suffix-tokens 128 --max-new 16 \
  --kv-cache-dtype rotg4:k4v4:s0 \
  --l1-checkpoints 4 --l2-mib 2048 --l3-mib 8192 \
  --l3-dir "$WORKDIR/kv_tier_l3" --device 0

# Section 4: マルチターン・エージェント負荷
ROCR_VISIBLE_DEVICES="$R9700_DEVICE" HSA_ENABLE_SDMA=0 \
  "$SHELF_BUILD/shelf-bench" multi-turn \
  --model-dir "$MODEL_QWEN4_35B" \
  --prompt-corpus "$PROMPT_CORPUS" --suffix-corpus "$SUFFIX_CORPUS" \
  --out "$WORKDIR/multi_turn.json" \
  --mode all --sessions 12 --turns 8 \
  --prefix-tokens 16384 --turn-prompt-tokens 128 --turn-gen-tokens 128 \
  --max-conc 4 --l1-checkpoints 4 --l2-mib 2048 --l3-mib 8192 \
  --kv-cache-dtype rotg4:k4v4:s0 --prefix-cache-policy geometric \
  --l3-dir "$WORKDIR/kv_tier_l3" --device 0
```
