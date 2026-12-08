# R9700 Local LLM Benchmark

AMD Radeon AI PRO R9700（32 GiB, `gfx1201`）におけるローカル LLM 推論エンジン比較および `shelf` 機能検証の静的ベンチマークダッシュボードです。

- **公開サイト（日本語）**: https://jyohukuchan.github.io/r9700-local-llm-bench/
- **English Version**: https://jyohukuchan.github.io/r9700-local-llm-bench-en/
- **再現パッケージ**: [再現キット一覧 (`repro/index.html`)](./repro/index.html) / [完全再現手順書 (`repro/REPRODUCE.md`)](./repro/REPRODUCE.md)

## 掲載内容

1. **推論エンジン比較 & 量子化精度検証（1× R9700）**: 主要ローカル推論エンジンのスループット、VRAM 占有量、KV キャッシュ・PLE 量子化精度（BF16 参照モデル出力との KLD / Top-1 一致率比較）
2. **6 構成スループット（R9700 1× / 2× / 4×）**: `shelf` による継続的バッチング（`c = 1..16`）、投機デコード（MTP / DFlash2・DFly2）、長文コンテキスト（2Ki / 16Ki / 128Ki）性能
3. **KV キャッシュ階層化（VRAM / RAM / NVMe SSD）**: 共通プリフィックス再利用時の TTFT 短縮・復元帯域・出力パリティ検証
4. **マルチターン・エージェント負荷（12 sessions × 8 turns）**: 高 KV 再利用パターンにおけるスループット・TTFT・キャッシュヒット率比較

## 注意事項

- 本リポジトリは静的ダッシュボード（HTML / CSS / JS）と集計済みベンチマーク JSON のみを公開しており、モデルの重みファイルは再配布していません。
- 各測定条件およびドラフトモデルの出所・確認事項はダッシュボード本文の注記を参照してください。
