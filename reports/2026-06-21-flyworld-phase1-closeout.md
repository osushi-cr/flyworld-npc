# FlyWorld Phase 1 終了記録

実施期間: 2026-06-21  
最終ステータス: **HYPOTHESIS REJECTED**

## 結論

「果蝿脳に着想を得た疎な再帰型世界モデルは、小型LSTMやTransformerより
大幅に低コストで、同等以上の生活適応性能を実現できる」というPhase 1仮説を
棄却する。

この結論は、生物模倣AI一般を否定するものではない。今回実装した構造、
2D生活環境、学習予算、CPU上のdense tensor実装という条件では、比較対象に
対する十分な優位性を確認できなかった、という限定された判断である。

## 当初仮説

FlyWorldは次の構造を持つ。

- 疎な再帰結合
- Dale則を模した興奮性・抑制性の符号
- 高速状態と低速状態
- 抑制項を持つ方策head
- 局所5×5観測だけを入力する世界モデル

比較対象は同程度のパラメータ数を持つLSTM、小型Transformer、ルールベース
方策とした。

Phase 1の主要な成功条件は次だった。

1. 同規模FlyWorldの生存性能が最強学習ベースラインの95%以上。
2. compact版も生存性能95%以上を維持。
3. 演算量50%以下、パラメータ30%以下、適応step50%以下のうち2条件以上。
4. 未知環境でルールベース以上。

## 実験結果

### 中規模v2

3 seeds、各8 scenario、各3 episodesで評価した。

| Model | Survival | Unseen | Ops | Params |
|---|---:|---:|---:|---:|
| FlyWorld | 445.51 | 458.56 | 291,584 | 31,966 |
| FlyWorld compact | 431.31 | 433.89 | 70,688 | 7,250 |
| LSTM | 454.93 | 448.22 | 244,360 | 32,078 |
| Transformer | 450.74 | 390.56 | 215,552 | 30,918 |
| Rule | 480.88 | 512.00 | 0 | 0 |

- 同規模FlyWorld / LSTM survival: **97.93%** — PASS
- compact / LSTM survival: **94.81%** — FAIL
- compact / LSTM operations: **28.93%** — PASS
- compact / LSTM parameters: **22.60%** — PASS
- compact unseen / Rule unseen: **433.89 / 512.00** — FAIL

同規模モデルは性能基準を満たしたが、計算量はLSTMやTransformerより多かった。
compact版はコスト削減には成功したものの、性能gateを満たさなかった。

### 待機報酬の修正

v1では生存報酬により、何もしないWAITが合理的になっていた。
目的なしWAITへ`-0.02`を追加した結果、FlyWorldのWAIT率は29.3%から9.0%へ
低下し、平均生存は386.99から445.51へ改善した。

これは環境設計上の問題修正として有効だったが、最終gate通過には足りなかった。

### compact decoder診断

factorized decoderがcompact版の予測損失悪化の原因かを、同一データ・seed・
300 updatesで診断した。

| Decoder | Validation total | Params |
|---|---:|---:|
| Factorized control | 0.6535361534670779 | 7,250 |
| Rank-15 low-rank | 0.7879973809970052 | 9,466 |

低ランクdecoderはvalidation lossを**20.57%悪化**させたため棄却した。

### 予防的食事報酬診断

有効EATかつ`0.5 <= hunger < 0.8`で学習時のみ`+0.10`を追加した。

| Condition | Preventive eating | Survival | Invalid EAT |
|---|---:|---:|---:|
| Control | 0.10 | 489.5 | 0.9839756811815636 |
| Treatment | 0.05 | 383.6 | 0.991831099528419 |

予防的食事率は50%低下、生存時間は105.9 steps悪化、無効EAT率も上昇した。
単純な報酬追加では有効行動の識別を学習できなかった。

## 撤退理由

1. 中核となる同規模構造は、LSTM/Transformerより低コストではなかった。
2. compact化すると性能が95%基準を下回った。
3. decoder変更と報酬調整の2診断が、いずれも明確に悪化した。
4. 次の候補であるaction maskingや有効行動auxiliary lossは、当初の
   「果蝿脳型構造による低コスト化」から離れ始めている。
5. 10-seedへ拡大しても、未知環境のルールベース基準を通過する見込みが低い。

これ以上の投資は研究としては成立するが、当初の低コストAI仮説を検証する
Phase 1としては費用対効果が低い。

## 成果

仮説自体は棄却したが、次を得た。

- モデル規模と性能を分離した比較方法
- 3-seed中規模から10-seedへ進む段階gate
- 報酬ハックを行動分布から発見する指標
- compactモデル7,250パラメータ・70,688 operationsの実装
- checkpointを残さない低ディスク実験ランナー
- 仮説を深追いせず棄却できる診断手順

## 再開条件

次のいずれかが成立するまで再開しない。

- 疎行列の理論的な演算削減が実測速度へ反映される実行基盤を使える。
- 有効行動識別を低コストで獲得できる新しい学習方法がある。
- FlyWorld構造が既存モデルより有利になる別タスクを事前に定義できる。
- 生物学的構造から期待する利点を裏付ける新しい研究結果がある。

## 関連資料

- `output/reports/2026-06-21-flyworld-medium-v2.md`
- `output/reports/2026-06-21-flyworld-compact-decoder-diagnostic.md`
- `output/reports/2026-06-21-flyworld-preventive-eating-diagnostic.md`
- `docs/superpowers/specs/2026-06-21-flyworld-npc-design.md`
- `06_code/flyworld-npc/`
