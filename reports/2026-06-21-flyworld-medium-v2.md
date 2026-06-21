# FlyWorld 中規模実験 v2 結果

実施日: 2026-06-21

## 結論

フル10-seed実験には進まない。

同一パラメータ規模のFlyWorldは生存性能基準を満たした。一方、低コスト版
`flyworld_compact` はベースライン比95%の生存性能基準をわずかに下回り、
未知環境ではルールベースにも届かなかった。

## 実験条件

- seeds: 0, 1, 2
- 収集エピソード: 60
- 事前学習: 300 updates
- PPO: 256 steps × 8 updates
- 評価: 3 episodes × 8 scenarios × 3 seeds
- 最大ステップ: 512
- 実行時間: 703.9秒
- 出力サイズ: 4,795,969 bytes
- failures: 0
- 実行コマンド:

```bash
/Users/yoshida/src/github.com/Stability-AI/stable-audio-3/.venv/bin/python \
  -m flyworld.cli.run_experiment \
  --config configs/medium.yaml \
  --output /tmp/flyworld-medium-v2
```

## 集計結果

| Model | Survival | Unseen | Return | Prediction loss | Ops | Params | Latency ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| FlyWorld | 445.51 | 458.56 | -0.532 | 0.530 | 291,584 | 31,966 | 0.639 |
| FlyWorld compact | 431.31 | 433.89 | -1.279 | 0.697 | 70,688 | 7,250 | 0.630 |
| LSTM | 454.93 | 448.22 | -0.387 | 0.509 | 244,360 | 32,078 | 0.311 |
| Transformer | 450.74 | 390.56 | -2.167 | 0.403 | 215,552 | 30,918 | 0.550 |
| Rule | 480.88 | 512.00 | 2.676 | - | 0 | 0 | 0.016 |

生存性能が最も高い学習ベースラインはLSTMだった。

- FlyWorld / LSTM: 97.93%（95%基準を通過）
- compact / LSTM: 94.81%（95%基準に0.19ポイント不足）
- compact / LSTM operations: 28.93%
- compact / LSTM parameters: 22.60%

## Phase gate

- matched survival: PASS
- compact survival: FAIL
- efficiency conditions: 3 / 3 PASS
- compact unseen >= Rule unseen: FAIL
- Phase 2 ready: **False**

## v1からの修正効果

生存報酬だけを得る目的なし待機に `-0.02` を追加した。全行動に占める
WAIT比率は次のように低下した。

| Model | v1 WAIT | v2 WAIT |
|---|---:|---:|
| FlyWorld | 29.3% | 9.0% |
| LSTM | 14.9% | 6.1% |
| Transformer | 37.7% | 12.2% |

通常FlyWorldの平均生存は386.99から445.51へ改善した。

## 次の判断

現時点で10-seedへ拡大しても、未知環境のルールベース基準を満たす可能性は
低い。次は計算量を増やす前に、以下を1-seed診断で切り分ける。

1. ルールベースだけが高い食事タイミングと資源再訪率を、学習報酬または
   auxiliary lossで獲得できるか。
2. compactのfactorized tile decoderによる予測損失悪化が、生存性能差の主因か。
3. adaptation stepsが0になるケースを、適応能力の成功として数えてよいか。

これらのいずれかが改善し、3-seed中規模で全gateを通過した場合のみ
10-seedフル実験へ進む。
