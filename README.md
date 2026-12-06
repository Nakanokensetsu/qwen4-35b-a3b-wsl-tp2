# qwen4-35b-a3b-wsl-tp2

**Qwen4-35B-A3B**(35B・アクティブ3B の MoE)を、**12GB の GPU 2枚**(RTX 5070 × 2、WSL2)で、**素の vLLM 0.34.0** とプラグインで動かすための一式です(vLLM 本体は書き換えません)。

重みは「混成」です。専門家(routed experts)は [trymirai/Qwen4-35B-A3B-S](https://huggingface.co/trymirai/Qwen4-35B-A3B-S) の 2〜5bit の trellis、それ以外は [halofx/Qwen4-35B-A3B-INT8-W8A16-GPTQ](https://huggingface.co/halofx/Qwen4-35B-A3B-INT8-W8A16-GPTQ) の INT8 を使っています。組み立て済みの重み: [nakanokensetsu/Qwen4-35B-A3B-hybrid-vllm-tp2](https://huggingface.co/nakanokensetsu/Qwen4-35B-A3B-hybrid-vllm-tp2)

- OpenAI 互換 API(思考・ツール呼び出し・画像入力)
- 文脈 131,072 トークン、同時 24 本、KV プール 約31万トークン
- 手元の実測(RTX 5070 × 2、TP=2 + expert parallel):

| 項目 | 値 |
|---|---|
| 生成 1本 | 約123 tok/s |
| 生成 8本同時(合計) | 約516 tok/s |
| 生成 16本同時(合計) | 約734 tok/s |
| 長文(約1万トークン)の最初の文字まで、4本が生成中 | 約2.7 秒 |
| 精度(手元の60問、思考 high) | 57/60 |

解説記事: [12GBのGPU2枚でQwen4-35B-A3Bを1日で27%速くした(Qiita)](https://qiita.com/nakanokensetsu/items/afcb96a28d9b9cae0e8b)

> **2026-12-06: 手元の本番では、Bonsai 2.5 27B(3値)に戻しました。**
> 日本語の長い回答の約8割に、英単語や中国語寄りの字が混ざるためです(例:「本日threeつのお願いを」「設計strengthが出ません」)。
> 業務文書・説明・日本史の8種類×8回=64本で数えた結果です。
>
> | 条件 | 崩れた本数 |
> |---|---|
> | この一式(運用の設定) | 52/64 |
> | 公式の推奨サンプリング | 52/64 |
> | 指示文で言語を指定 | 54/64 |
> | `QWEN4_AR_INT8=0`(GPU間通信の int8 を切る) | 53/64 |
> | 参考: Bonsai 2.5 27B(3値、同じ条件) | 20/64 |
>
> BF16 でも同じ混入が報告されているので([HF #45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45)、[QwenLM/Qwen4 #15](https://github.com/QwenLM/Qwen4/issues/15))、この一式の量子化や高速化のせいではなく、モデルの癖と判断しています。
> 速さはこちらが上です(生成1本 約123 vs 約92 tok/s)。
> 詳しくは [Qwen4-35B-A3B を本番で2日使って27Bに戻した話(Qiita)](https://qiita.com/nakanokensetsu/items/fbfbefcd8e31c884c606)

## 中身

| パス | 内容 |
|---|---|
| `setup.sh` | venv 作成 → vLLM 0.34.0 → 2つのプラグイン → スケジューラ用に bonsai-27b-wsl-tp2 を取得 |
| `requirements-lock.txt` | 動作確認した環境のパッケージの版(vLLM 0.34.0、torch 2.14.0+cu130 など)をすべて固定 |
| `prepare_model.sh` | 組み立て済みの重み(約27GB)のダウンロード |
| `serve.sh` | 起動スクリプト。高速化はすべて環境変数でオン/オフ |
| `qwen4_s_plugin/` | vLLM プラグイン `qwen4_s`。Mirai の公開プラグイン(0.1.0)を元に、TP=2 + expert parallel、混成の量子化設定、n-gram 表と埋め込みの SSD 化、自作カーネル、今回の高速化を足したもの |
| `qsa_oscar_plugin/` | vLLM プラグイン `qsa_oscar`。QSA(疎アテンション)層の KV を OSCAR(回転 + 低ビット、`turboquant_k3v2_oscar`)で持つ |
| `tools/` | 混成の重みの組み立て(`make_hybrid.py` ほか)と、カーネルの単体試験 |
| `bench/` | 速さの計測(`benchab.py`: 1/8/16本、`loadc2.py`: 長文+短文、`gap8.py`: 停止の記録) |

スケジューラ(読み込みを短い順に配る・1ステップの上限)と、特定の文字種を出さない logits processor は、[bonsai-27b-wsl-tp2](https://github.com/Nakanokensetsu/bonsai-27b-wsl-tp2) のものをそのまま使います(`setup.sh` が取得します)。

## 動作確認した環境

| 項目 | 内容 |
|---|---|
| GPU | RTX 5070 12GB × 2(sm_120)。2枚目は PCIe x4 |
| OS | Windows 11 + WSL2(Ubuntu)、RAM 64GB を WSL に割り当て |
| ドライバ | CUDA 13.0 対応の NVIDIA ドライバ(Windows 側) |
| Python | 3.12(uv が用意する) |

ほかの GPU では未確認です。sm_120 以外では `TORCH_CUDA_ARCH_LIST` を変えてください。

`setup.sh` と `serve.sh` は手元で動いている環境から組み立てたもので、まっさらな環境で一から通したことはまだありません。うまくいかない点があれば issue で教えてください。

## 手順

```bash
git clone https://github.com/Nakanokensetsu/qwen4-35b-a3b-wsl-tp2.git
cd qwen4-35b-a3b-wsl-tp2
./setup.sh           # 15〜30分
./prepare_model.sh   # 約27GB
./serve.sh           # 初回は 3〜5 分(カーネルのコンパイルと CUDA グラフ)
```

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"17×23は?"}]}' | python3 -m json.tool
```

## 高速化のオン/オフ(serve.sh の環境変数)

| 変数 | 既定 | 内容 | 効果(手元) |
|---|---|---|---|
| `QWEN4_SHM_AR` | 1 | 32KiB 以下の all-reduce を、ホストの共有メモリ(`/dev/shm` を `cudaHostRegister`)経由の1カーネルで行う。NCCL とビット一致 | 1本 97→107 tok/s |
| `QWEN4_EARLY_NGRAM` | 1 | SSD 上の n-gram 表の行番号の計算と転送を、埋め込みの待ち合わせより前に積む(1トークンあたりの待ち合わせを2回→1回) | 1本 107→115 |
| `--cudagraph-capture-sizes` | 1〜512 | CUDA graph を 512 トークンまで記録(既定は 48 まで。それを超える読み込みは CPU が1つずつ指示していた) | 長文 3.3→2.8 秒 |
| `QWEN4_FUSE_BA` | 1 | GDN 層の `in_proj_ba`(各 GPU 32行)を `in_proj_qkvz` の後ろにつなげて Marlin 1回に(256の倍数まで0詰め) | 1本 116→123 |
| `KVBYTES` | 923000000 | KV プールの大きさを固定(下の注意) | — |
| `QWEN4_AR_INT8` | 1 | 長い読み込み(192行以上)の all-reduce を int8 で交換 | 長文の読み込み |
| `SCHED` | 1 | bonsai-27b-wsl-tp2 のスケジューラ(読み込みを短い順、生成中は1ステップ512トークンまで) | 長文中の短文 |
| `QWEN4_STEPTIME` / `QWEN4_STALLLOG` | 0 | 調査用のログ(1ステップの内訳、遅いステップ) | — |

### 注意: WSL2 での KV の自動見積もり

`QWEN4_FUSE_BA=1` のとき、起動中に GPU0 だけ「PyTorch の外の使用量」が約0.7GiB 多く見え、vLLM の自動見積もりで KV プールが0になることがあります。`nvidia-smi` で見る実際の使用量はほとんど変わらないので、数え方のずれです。そのため `KVBYTES` で KV の大きさを固定しています。GPU のメモリが違う場合は `KVBYTES=` (空)で自動にするか、値を調整してください。

## 試して採用しなかったもの

| 試したこと | 結果 |
|---|---|
| 先読み(MTP、専門家は4bit) | 1本 +20%、16本 −35%、プール 31万→17万 |
| 自作の W8A16 GEMV | 本番の Marlin に全域で負け |
| ハイパーコネクションの int8 化 | 重みに外れ値が多く、誤差 約1%(文字が崩れる) |
| ブロック区切りに合わせた上限(2176 / 544) | 生成中の長文が 2.8→4.8 秒に悪化 |

## ライセンス

Apache-2.0。元にしたもの(すべて Apache-2.0): Qwen4-35B-A3B(Qwen)、Qwen4-35B-A3B-S と qwen4_s プラグイン(Mirai)、Qwen4-35B-A3B-INT8-W8A16-GPTQ(halofx)、vLLM。`NOTICE` を見てください。
