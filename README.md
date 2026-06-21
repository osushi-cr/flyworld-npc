# FlyWorld NPC Phase 1

果蝿脳に着想を得た疎な再帰型世界モデルを、LSTM、小型Transformer、ルールベースNPCと比較する2D生活適応実験です。

## 実行環境

- Python 3.10
- PyTorch 2.5以上
- NumPy 1.24以上
- PyYAML 6以上
- pytest 8以上

依存を新規導入する場合:

```bash
cd 06_code/flyworld-npc
python3 -m pip install -r requirements.txt
```

既存venvを使う場合は、以降の`python3`をそのvenvのPythonへ置き換えます。

## 検証

```bash
python3 -m pytest -q
python3 -m flyworld.cli.evaluate --smoke --seeds 0 --episodes 2 --output output/smoke
```

スモーク実験はネットワークを使わず、全4方式、全8シナリオを小さな予算で通します。科学的な結論には使用しません。

## 本実験

```bash
python3 -m flyworld.cli.collect \
  --episodes 1000 \
  --output output/datasets/all.npz \
  --seed 0

python3 -m flyworld.cli.pretrain \
  --model flyworld \
  --dataset output/datasets/train.npz \
  --validation output/datasets/validation.npz \
  --seed 0 \
  --max-updates 10000 \
  --output output/runs/flyworld-seed0

python3 -m flyworld.cli.train_policy \
  --model flyworld \
  --checkpoint output/runs/flyworld-seed0/best.pt \
  --seed 0 \
  --freeze-world-model true \
  --output output/policies/flyworld-seed0

python3 -m flyworld.cli.evaluate \
  --config configs/experiment.yaml \
  --policy-dir output/policies \
  --output output/evaluation
```

LSTMとTransformerも`--model`だけを変え、同じデータ分割、損失、更新回数、方策学習条件で実行します。評価前に各モデル・各シードの方策を`output/policies/{model}-seed{seed}/policy.pt`へ作成してください。非スモーク評価は欠けたチェックポイントを暗黙に代替せず、エラー終了します。

## 出力

- `summary.json`: モデル別の生存時間、報酬、計算コスト、メモリ
- `report.md`: 人間向け比較表
- `phase-gate.json`: Phase 2移行条件の判定理由
- `episodes.jsonl`: 全エピソードの定量ログ
- `failures.jsonl`: NaN、発散、実行時例外
- `replays/*.json`: 位置と行動の再生用ログ
- `best.pt` / `last.pt`: モデル、最適化器、乱数状態を含むチェックポイント

同じ設定とシードでは同じマップと収集方策を使用します。途中再開は`load_checkpoint`でモデル、最適化器、Python、NumPy、PyTorchの乱数状態を復元します。

## 制約

Phase 1は2Dグリッド環境のみです。簡易3Dへの移植は`phase-gate.json`が成功条件を満たした後、別計画で実施します。

## 中規模実験

3シードで学習曲線と適応性能を確認してから、本実験へ拡大します。

```bash
python3 -m flyworld.cli.run_experiment \
  --config configs/medium.yaml \
  --output /tmp/flyworld-medium
```

中間チェックポイントは方策へ取り込んだ後に削除し、成果物容量を抑えます。

## Compact decoder診断

```bash
python3 -m flyworld.cli.run_decoder_diagnostic \
  --config configs/decoder-diagnostic.yaml \
  --output /tmp/flyworld-decoder-diagnostic
```

同一dataset・seed・300 updatesでfactorized decoderとrank-15直接decoderを
比較します。policy学習と環境評価は実行しません。

## 予防的食事A/B診断

```bash
python3 -m flyworld.cli.run_preventive_eating_diagnostic \
  --config configs/preventive-eating-diagnostic.yaml \
  --output /tmp/flyworld-preventive-eating-diagnostic
```

同一のcompact世界モデルとpolicy初期化から、学習時のみ`+0.10`の予防的食事
bonusを加えたTreatmentを比較します。評価時の環境報酬は変更しません。
