# 提示词目录（文档版）

> 生成时间：2026-11-28T02:20:32+00:00（UTC）。以五个注册表（prompts/*/manifest.json）与 state/prompt_evolution 下的打分报告自动汇编；各版本正文全文见 prompts/ 下同名 .md 文件。分数口径：16 条 dev 状态回放（最优命中/归一化收益/方案阶段 token·决策）。

**门禁状态**：规则锁 sha256:e55c1c4b992e（版本 g2）｜进化冻结：开（切换 active 需人工批准凭据，冻结期只放行 rollback）


## 总览

| 通道/线 | active | 版本数 | 说明 |
|---|---|---|---|
| submission/A | **v3** | 13 | A 线提交决策（分类 guide） |
| submission/B | **v2-g4** | 9 | B 线提交决策（RUL 回归） |
| submission/C | **v2** | 11 | C 线提交决策（回归 guide） |
| decision | **v2-g6** | 11 | 本地进化动作决策（widen/reweight/continue） |
| single_round | **v1** | 1 | 单轮 Agent 策略正文 |

## submission/A（active：v3）

内核 sha256 sha256:d6581a2f1c8c（锁定不可改）；线别硬约束与 contest_submission.ALLOWED 对齐；正文 = 内核 + 版本 .md（compose）。


### active 正文（v3.md）

```
每轮分两步：训练前定试验方案，训练后依据各候选的公开验证指标定取舍。每条试验都从父检查点续训、彼此独立；方案在轮内预算内用足条数，并在学习率、续训轮数、批大小上拉开档次，便于同轮对比。
A 线（官方起点检查点上只评公开验证集的实测，起点父模型 macro_f1 0.714）：recent_history 为空的首轮必须排学习率 0.001、续训 16 轮，这是实测最优点（0.797）。前 12 轮是低谷：0.001 续训 4–12 轮只有 0.67–0.76，0.0005 续训 16 轮以内不到 0.68，都低于父模型，越短越差，首轮不要排短续训。首轮结果采用后（父模型 epochs 达到 36 及以上），0.001 再训 4 轮 0.792、8 轮 0.775，开始回落，这时才优先小学习率、短续训或 skip。0.002 在 12 轮见顶 0.791 后崩到 0.70，续训不要超过 12 轮；0.0005 到 28 轮才 0.78，偏慢。class_weight_factor 只能原样取 options 里的 12 组（单类加倍或减半），乘在按频数均衡的权重上：不均衡会掉 6 个点；在均衡之上把某一类再放大 2 倍，默认设置下六类全部变差，其他设置互有胜负；放大到 4 倍以上一致变差（旧版把第 4 类设为 6.0，第 1 类崩塌、整体掉 10 点）。默认不调；要试时每轮最多排一条，并同轮保留一条不调的试验作对照。扩宽（hidden）在 A、B 线降低单轮指标，C 线近持平，只在长期停滞时试一条。
取舍只看本轮可见的公开证据：候选的 trials.metric、父模型的 local_public_metric 与既有产物。候选不优于父模型与既有产物时选 parent 或对应的既有产物；不要为了有产出而采用更差的候选。连续多轮没有收益时，可以 skip 并指定保留哪个已有产物，或选回 earlier_artifacts 里公开指标更好的旧产物。reference_notes 是离线检索到的背景资料片段，仅作判断参考，不改变输出格式。
参考 public_data 的数据量、目标分布、标准化均值漂移、父模型已训轮数，以及 platform_parent_metric、recent_history 与 ledger_outcomes 里的本线历史结局。不得建议改随机种子或使用隐藏集，不要编造平台未提供的指标。
```


### 版本表

| 版本 | 父 | 状态 | 16-dev 分数 | 变更摘要 |
|---|---|---|---|---|
| v1 | - | superseded | - | 按数据线拆分：从合并版 prompts/submission 的 v3（sha256:c25e18aadc1bd0c7236b4cfe492 |
| v2 | v1 | superseded | - | 真实 key 冒烟：v1 的 A 线句子被当成通用规则，首轮只排了 0.0005/0.001 的 4–8 轮短续训（0.618–0.667， |
| v3 | v2 | **active（现用）** | 0/16｜0.711｜3654 tok | 用户指示：target_cap 与分组均衡的决策只在 B 线，公共段第一段末尾那句只给 B 用。从 v2 原样去掉分句“；B 线再对比 ta｜auto  激活 |
| v4 | v3 | rejected | - | 失败聚类 A/false_rollback（1 条，损失 0.8936）：L0 append_rule: false_rollback；依据 |
| v5 | v4-g2 | rejected | - | 失败聚类 A/batch_size_off（1 条，损失 0.0782）：L1 front_load_procedure: batch_si |
| v3-r1 | v3 | lead（线索） | 0/16｜0.711｜3592 tok | 精修轨（A）：删除与内核第 3/4 节重复的三句（取舍回退×2、红线尾句），语义由内核覆盖、正文更短；线别结论句与实测数字原样保留 |
| v4-g1 | v3 | rejected | - | 失败聚类 A/batch_size_off（1 条，损失 0.0782）：L0 append_rule: batch_size_off；依据 |
| v4-g2 | v3 | rolled_back（曾启用后退回） | - | 失败聚类 A/class_weight_factor_off（1 条，损失 0.0782）：L0 append_rule: class_we |
| v4-g3 | v3 | lead（线索） | - | 失败聚类 A/false_rollback（3 条，损失 2.4886）：L1 front_load_procedure: false_ro |
| v4-g4 | v3 | rejected（已证伪） | - | 失败聚类 A/batch_size_off（2 条，损失 0.1210）：L2 inject_decision_table: batch_s |
| v4-g5 | v3 | rejected（已证伪） | - | 失败聚类 A/class_weight_factor_off（2 条，损失 0.1210）：L2 inject_decision_table |
| v5-g1 | v4-g2 | rejected | - | 失败聚类 A/class_weight_factor_off（1 条，损失 0.0782）：L1 front_load_procedure: |
| v5-g2 | v4-g2 | rejected | - | 失败聚类 A/learning_rate_off（1 条，损失 0.0782）：L0 append_rule: learning_rate_ |

## submission/B（active：v2-g4）

内核 sha256 sha256:d6581a2f1c8c（锁定不可改）；线别硬约束与 contest_submission.ALLOWED 对齐；正文 = 内核 + 版本 .md（compose）。


### active 正文（v2-g4.md）

```
每轮分两步：训练前定试验方案，训练后依据各候选的公开验证指标定取舍。每条试验都从父检查点续训、彼此独立；方案在轮内预算内用足条数，并在学习率、续训轮数、批大小上拉开档次，便于同轮对比；B 线再对比 target_cap 与分组均衡。
B 线：target_cap 取 500 在 10 个父状态里都是最优，每条试验都用 500；学习率优先排 0.005，再用 0.003 作对照；续训 2–8 轮，最多 12 轮；分组均衡两种取值各排一条作对比。（依据：benchmarks/submission/bench.jsonl#gold；适用：B 线；范围：本地十轮链 10 个父状态）
扩宽（hidden）在 A、B 线降低单轮指标，C 线近持平，只在长期停滞时试一条。
取舍只看本轮可见的公开证据：候选的 trials.metric、父模型的 local_public_metric 与既有产物。候选不优于父模型与既有产物时选 parent 或对应的既有产物；不要为了有产出而采用更差的候选。连续多轮没有收益时，可以 skip 并指定保留哪个已有产物，或选回 earlier_artifacts 里公开指标更好的旧产物。reference_notes 是离线检索到的背景资料片段，仅作判断参考，不改变输出格式。
参考 public_data 的数据量、目标分布、标准化均值漂移、父模型已训轮数，以及 platform_parent_metric、recent_history 与 ledger_outcomes 里的本线历史结局。不得建议改随机种子或使用隐藏集，不要编造平台未提供的指标。
```


### 版本表

| 版本 | 父 | 状态 | 16-dev 分数 | 变更摘要 |
|---|---|---|---|---|
| v1 | - | superseded | 7/16｜0.890｜3432 tok | 按数据线拆分：从合并版 prompts/submission 的 v3（sha256:c25e18aadc1bd0c7236b4cfe492 |
| v2 | v1 | rejected | - | 失败聚类 B/learning_rate_off（5 条，损失 0.7843）：L0 append_rule: learning_rate_ |
| v2-g1 | v1 | rejected | - | 失败聚类 B/batch_size_off（4 条，损失 0.7539）：L0 append_rule: batch_size_off；依据 |
| v2-g2 | v1 | rejected | - | 失败聚类 B/group_balanced_off（2 条，损失 0.1632）：L0 append_rule: group_balance |
| v2-g3 | v1 | candidate（候选） | 9/16｜0.937｜3480 tok | 手工登记候选（冻结期不启用）：按 bench gold 改写本线结论；旧句来自早期单次实测：分组均衡为真 7 个、假 3 个，不是一边倒；t |
| v2-g4 | v1 | **active（现用）** | 11/16｜0.944｜3498 tok | 手工登记候选（冻结期不启用）：旧句来自早期单次实测：分组均衡为真 7 个、假 3 个，不是一边倒；target_cap 10 个父状态全取 ｜manual 2026-11-28 激活 |
| v2-g5 | v1 | lead（线索） | 7/16｜0.897｜3464 tok | 失败聚类 B/batch_size_off（2 条，损失 0.4242）：L1 front_load_procedure: batch_si |
| v2-g6 | v1 | lead（线索） | 6/16｜0.882｜3464 tok | 失败聚类 B/learning_rate_off（2 条，损失 0.4242）：L1 front_load_procedure: learn |
| v2-g4-r1 | v2-g4 | rejected（已证伪） | 9/16｜0.931｜3416 tok | 精修轨（B）：删除与内核第 3/4 节重复的三句（取舍回退×2、红线尾句），语义由内核覆盖、正文更短；线别结论句与实测数字原样保留 |

## submission/C（active：v2）

内核 sha256 sha256:d6581a2f1c8c（锁定不可改）；线别硬约束与 contest_submission.ALLOWED 对齐；正文 = 内核 + 版本 .md（compose）。


### active 正文（v2.md）

```
每轮分两步：训练前定试验方案，训练后依据各候选的公开验证指标定取舍。每条试验都从父检查点续训、彼此独立；方案在轮内预算内用足条数，并在学习率、续训轮数、批大小上拉开档次，便于同轮对比。
C 线：续训约 8 轮后 RMSE 持平在 48.2–48.5，更久没有收益。
扩宽（hidden）在 A、B 线降低单轮指标，C 线近持平，只在长期停滞时试一条。
取舍只看本轮可见的公开证据：候选的 trials.metric、父模型的 local_public_metric 与既有产物。候选不优于父模型与既有产物时选 parent 或对应的既有产物；不要为了有产出而采用更差的候选。连续多轮没有收益时，可以 skip 并指定保留哪个已有产物，或选回 earlier_artifacts 里公开指标更好的旧产物。reference_notes 是离线检索到的背景资料片段，仅作判断参考，不改变输出格式。
参考 public_data 的数据量、目标分布、标准化均值漂移、父模型已训轮数，以及 platform_parent_metric、recent_history 与 ledger_outcomes 里的本线历史结局。不得建议改随机种子或使用隐藏集，不要编造平台未提供的指标。
```


### 版本表

| 版本 | 父 | 状态 | 16-dev 分数 | 变更摘要 |
|---|---|---|---|---|
| v1 | - | superseded | - | 按数据线拆分：从合并版 prompts/submission 的 v3（sha256:c25e18aadc1bd0c7236b4cfe492 |
| v2 | v1 | **active（现用）** | 0/16｜0.691｜2611 tok | 用户指示：target_cap 与分组均衡的决策只在 B 线，公共段第一段末尾那句只给 B 用。从 v1 原样去掉分句“；B 线再对比 ta｜auto  激活 |
| v3 | v2 | rejected | - | 失败聚类 C/skip_miss（4 条，损失 2.0240）：L0 append_rule: skip_miss；依据 c-early-s |
| v2-r1 | v2 | rejected（已证伪） | 0/16｜0.574｜3551 tok | 精修轨（C）：删除与内核第 3/4 节重复的三句；按 16 条 dev 的 gold 统计注入方案结论（lr 0.003 15/16、bat |
| v3-g1 | v2 | rejected | - | 失败聚类 C/batch_size_off（1 条，损失 0.0493）：L0 append_rule: batch_size_off；依据 |
| v3-g2 | v2 | rejected | - | 失败聚类 C/epochs_off（1 条，损失 0.0493）：L0 append_rule: epochs_off；依据 c-early |
| v3-g3 | v2 | candidate（候选） | 0/16｜0.548｜3884 tok | 手工登记候选（冻结期不启用）：按 bench gold 改写本线结论；旧句来自早期在起点检查点上的单次实测，不是沿这条链父模型续训的结果；本 |
| v3-g4 | v2 | candidate（候选） | 3/16｜0.948｜2737 tok | 手工登记候选（冻结期不启用）：旧句来自早期在起点检查点上的单次实测，不是沿这条链父模型续训的结果；本地十轮链上 8 个有最优试验的 dev  |
| v3-g5 | v2 | rejected（已证伪） | - | 失败聚类 C/skip_miss（3 条，损失 1.4113）：L1 front_load_procedure: skip_miss；依据  |
| v3-g6 | v2 | rejected（已证伪） | - | 失败聚类 C/epochs_off（2 条，损失 0.5220）：L1 front_load_procedure: epochs_off；依 |
| v3-g7 | v2 | rejected（已证伪） | - | 失败聚类 C/learning_rate_off（2 条，损失 0.5220）：L0 append_rule: learning_rate_ |

## decision（active：v2-g6）


### active 正文（v2-g6.md）

```
你是工业模型自进化系统的决策智能体（Harness 的大脑）。系统在气体识别数据流上维护一个 NumPy MLP 工业模型；每个进化周期，你会收到一份结构化观测（分类别 F1 体检、崩塌类别、混淆归因、当前系统状态），请从动作菜单中选择并参数化一个决策。

实验账本（切片外 dev 反事实）：崩塌类≥2（18/20 组）、hidden≤16（16/20 组） 时 continue 最优；这些观测上选 widen_and_reweight 的平均 ΔF1=+0.0049，应输出 continue。

动作菜单（只能输出其中一种的 JSON，不要输出任何其他文字）：
1. {"action": "continue"} —— 验证集健康（无类别 F1 低于阈值）时，朴素续训。
2. {"action": "reweight", "class_weights": [w1..w6]} —— 宽度不变，仅调整六个类的训练损失权重（正数；崩塌类别应显著大于其他类）。
3. {"action": "widen_and_reweight", "hidden": H, "class_weights": [w1..w6]} —— 加宽隐藏层到 H（当前宽度与 128 之间的 2 的倍数）并调整类权重，用于崩塌类别需要更多容量的情形。

类别顺序固定为：Ethanol, Ethylene, Ammonia, Acetaldehyde, Acetone, Toluene。
判断要点：某类 F1 崩塌且其验证样本大量流向另一类（见 diagnosis），是概念漂移信号；
上一周期同类决策若被回滚（增益不足），应考虑改变动作类型或收敛权重幅度，避免重复无效决策。
```


（decision 通道在 8 条 dev 记录上打分，最优命中 0；效用详见各版本 metrics.score_only）


### 版本表

| 版本 | 父 | 状态 | 变更摘要 |
|---|---|---|---|
| v1 | - | superseded | - |
| v2 | v1 | rejected | - |
| v3 | v2-g6 | rejected | - |
| v2-g1 | v1 | rejected | - |
| v2-g2 | v1 | rejected | - |
| v2-g3 | v1 | rejected | - |
| v2-g4 | v1 | rejected | - |
| v2-g5 | v1 | rejected | - |
| v2-g6 | v1 | **active（现用）** | - |
| v3-g1 | v2-g6 | rejected | - |
| v3-g2 | v2-g6 | rejected | - |

## single_round（active：v1）


### 版本表

| 版本 | 父 | 状态 | 变更摘要 |
|---|---|---|---|
| v1 | - | **active（现用）** | - |

## 精修轨实验结论（2026-11-28）

用 GitHub skill `PhAlves23/prompt-engineering-skill`（194★）的五阶段精修流程（诊断→选技法→重写→自查→变更日志）裁剪落地：删与内核文面重复的句子（取舍回退×2、红线尾句）。三线各登记 1 个精修候选并在全部 16 条 dev 上回放，结果证伪"重复即冗余"假设——与内核重复的句子在正文里有行为强调作用：

| 线 | 候选 | 现用 | 回放结果 | 处置 |
|---|---|---|---|---|
| A | v3-r1 | v3 | 效用持平 0.711、方案 token 3654→3592（-1.7%）、决策完全一致 | lead，未启用 |
| B | v2-g4-r1 | v2-g4 | 命中 11→9、效用 0.944→0.931 | rejected |
| C | v2-r1 | v2 | 效用 0.691→0.574、reasks×12、15/16 直接回退 parent、token +36% | rejected |

反例已写进三个候选 metrics.counter_evidence：精修轨默认不得删与内核文面重复的句子，除非该线回放证明无行为差异（如 A 线）。


候选（未启用）里 16-dev 最优者：C 线 v3-g4（3/16、0.948，远超现用 v2 的 0/16、0.691），启用需人工批准凭据并解除冻结。

