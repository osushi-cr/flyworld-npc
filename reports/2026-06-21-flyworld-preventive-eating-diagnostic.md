# FlyWorld 予防的食事報酬 診断結果

実施日: 2026-06-21

## 結論

**FAIL。予防的食事bonus `+0.10`は採用しない。**

TreatmentはControlに対して予防的食事率が50%低下し、平均生存時間も
105.9 steps悪化した。無効EAT率も上昇したため、3-seed中規模再評価には
進まない。

## 実験条件

- model: `flyworld_compact`
- seed: 0
- 収集: 60 episodes
- 事前学習: 300 updates
- PPO: 256 rollout steps × 8 updates
- Treatment bonus: 有効EATかつ`0.5 <= hunger < 0.8`で`+0.10`
- 評価: known/unseen各5 episodes
- max steps: 512
- 実行時間: 60.958096981048584秒
- 出力サイズ: 1,062,936 bytes
- checkpoint残存: 0

```bash
/Users/yoshida/src/github.com/Stability-AI/stable-audio-3/.venv/bin/python \
  -m flyworld.cli.run_preventive_eating_diagnostic \
  --config configs/preventive-eating-diagnostic.yaml \
  --output /tmp/flyworld-preventive-eating-diagnostic
```

## 結果

| Condition | Preventive eating rate | Survival | Invalid EAT rate | Updates |
|---|---:|---:|---:|---:|
| Control | 0.10 | 489.5 | 0.9839756811815636 | 8 |
| Treatment | 0.05 | 383.6 | 0.991831099528419 | 8 |

- preventive eating improvement: `-0.5`（50%悪化）
- survival difference: `-105.9 steps`
- invalid EAT rate difference: `+0.0078554183468554`

## Gate

- 予防的食事率を20%以上改善: **FAIL**
- 平均生存時間を維持: **FAIL**
- 無効EAT率を悪化させない: **FAIL**
- 両条件がPPO 8 updates完了: **PASS**
- 全指標finite: **PASS**
- 総合判定: **FAIL**

## 解釈

学習bonusは有効EATにだけ付与したが、方策は有効な食事状態の識別を獲得せず、
全EATの約99%が無効だった。単純な報酬追加では、FOOD上にいることと空腹状態を
結び付ける学習信号として不十分である。

次は報酬をさらに強めず、世界モデルのlatentへ「現在地が食料か」「食事可能か」
を予測させるauxiliary loss、またはinvalid action maskingを別々に診断する。
資源再訪を扱う前に、現在観測内の有効行動識別を解決する必要がある。

## Phase判断

3-seed中規模再評価と10-seed本実験は実行しない。Phase 1完了までの残りは、
次の有効行動識別診断、その合格後の3-seed中規模、全gate通過後の10-seed本実験
の最短3段階となる。
