# FlyWorld Compact Decoder 診断結果

実施日: 2026-06-21

## 結論

**FAIL。低ランク直接decoderは採用しない。**

rank-15低ランク直接decoderはパラメータ上限を満たしたが、同一データ・seed・
300 updatesで現行factorized decoderよりvalidation total lossが20.57%悪化した。
compactモデルの予測損失が高い主因をfactorized decoderの表現制約とは判断しない。

次は設計どおり、資源行動報酬またはauxiliary lossの1-seed診断へ進む。

## 実験条件

- seed: 0
- データ収集: 60 episodes
- 事前学習: 各モデル300 updates
- dataset split: 両モデルで共通
- policy学習: なし
- 環境評価: なし
- 実行時間: 95.3193941116333秒
- 出力サイズ: 1,053,628 bytes
- checkpoint残存: 0
- 実行コマンド:

```bash
/Users/yoshida/src/github.com/Stability-AI/stable-audio-3/.venv/bin/python \
  -m flyworld.cli.run_decoder_diagnostic \
  --config configs/decoder-diagnostic.yaml \
  --output /tmp/flyworld-decoder-diagnostic
```

## 結果

| Model | Validation total | Tiles | Internal | Reward | Death | Params |
|---|---:|---:|---:|---:|---:|---:|
| flyworld_compact | 0.6535361534670779 | 0.6038861544508684 | 0.04320407601220435 | 0.0003706847043902503 | 0.012521155889293081 | 7,250 |
| flyworld_compact_low_rank | 0.7879973809970052 | 0.7332872804842497 | 0.04827665981689566 | 0.00047858371265312215 | 0.01238828985706756 | 9,466 |

改善率:

```text
(0.6535361534670779 - 0.7879973809970052) / 0.6535361534670779
= -0.20574413032331318
```

TreatmentはControlより20.57%悪化した。悪化の大部分はtile loss
（0.603886→0.733287）による。

## Gate

- validation total lossを5%以上改善: **FAIL**
- trainable parameters 9,623以下: **PASS**
- 両モデルが300 updates完了: **PASS**
- 全validation lossがfinite: **PASS**
- 総合判定: **FAIL**

## 判断

低ランク化は位置別出力を可能にしたものの、rank 15のボトルネックがtile予測に
必要な情報を失わせた。パラメータ上限内でdecoderだけを置換する方向は棄却する。

compactの生存性能と未知環境性能を改善する次の診断対象は、ルールベースとの差が
大きかった食事タイミングと資源再訪行動とする。10-seed実験には進まない。
