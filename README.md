# A/B/C 官方 SDK Harness

本目录现在以 `contest_harness` 1.0.5 的 `contest.harness.workspace.v2` 协议为主，复用三个任务起点包中的统一 NumPy MLP 基线。旧的 CSV/sklearn 闭环仍可用于本地开发，但不是比赛提交入口。

## 官方入口

镜像内将本目录作为 `/app`，安装 SDK 和 `requirements.txt` 后，使用固定命令：

```text
python3 /app/harness.py describe
python3 /app/harness.py train
python3 /app/harness.py predict
```

- `harness.py` 是 SDK 原版模板入口。
- `contest_submission.py` 实现 `train(rnd)`、`predict(sample, model_dir)`，并声明同时支持 `classification` 与 `regression`。
- `baselines/` 来自 B 起点包的更新版统一实现，兼容 A/B/C；配置位于 `baselines/configs/`。

不要在源码、镜像或训练记录中写 PyTRiO API Key，也不要把 `rnd.prompt` 再发给模型；宿主负责附加官方提示。

## 每轮训练行为

1. 只读取 `rnd.data` 指向的公开 `train.jsonl` 和 `validation.jsonl`。训练仅使用 train，validation 只用于诊断和平台/本地评估；两集合 ID 不得重叠，顶层 `id`、`meta` 不作为模型输入。
2. 通过 `rnd.parent.path()` 读取并校验父 `checkpoint.npz`，实际续训并保留权重、Adam、标准化参数、目标缩放、随机种子和网络宽度。
3. 汇总公开数据量、目标分布、标准化均值漂移和父模型本地验证诊断，第一次调用真实的 `rnd.model()` 定本轮方案：`{"action":"skip","select":…}` 直接保留某个已有产物，或 `{"action":"train","trials":[…]}` 给出 1..`max_trials` 条试验（总 epoch 开销不超过 `max_epoch_cost`）。策略提示词按数据线分目录：评测机给出 A/B/C 分类后，从 `prompts/submission/<A|B|C>/manifest.json` 的 active 版本读取并校验 sha256；缺目录、注册表不是这条线、版本漂移都直接失败，不回退到别的线。JSON 字段与参数白名单由代码固定。
4. 每条试验从同一个父检查点独立续训（扩宽时先迁入旧权重），保留权重、Adam、标准化参数、目标缩放、随机种子。可选字段：`hidden`（扩宽档位）；A 线另有 `class_weight_factor`，只能原样取 12 组白名单之一（单个类加倍或减半，其余为 1），全 1 等同不填。
5. 训练之后、提交之前第二次调用 `rnd.model()` 定取舍：从 `parent`、`trial:N` 和本数据集既有产物里选一个。只有被选中的试验才 `submit_candidate`（含检查点、训练记录、决策与提示词版本留痕和对应源码，`predict_argv` 固定为官方预测入口）；选 `parent` / 既有产物 / skip 的轮次不提交候选。没有自动闸门、代理 guard 或 min_delta。
6. 回复无效或越界时，把校验错误原文回给模型重问一次，仍不通过则本轮直接报错失败，不做确定性回退；`configuration.corrective_reasks` 记录重问次数。
7. 使用 `state_workspace()` 复制并更新状态，保存决策、平台候选摘要与选择原因，再调用 `finish()`，引用本轮真实 `model_call_ids` 和实际读取的 `history_ids`。

## 任务合同

| 数据集 | 任务 | 输入/输出 | 主指标 | 默认结构 |
|---|---|---|---|---|
| A | 六类气体分类 | 128 维；六类概率 | Macro-F1，越高越好 | hidden=32，lr=0.003，batch=128 |
| B | 轴承 RUL 回归 | 34 维；非负分钟数 | RMSE，越低越好 | hidden=24，lr=0.003，batch=128 |
| C | 涡扇 RUL 回归 | 24 维；非负循环数 | RMSE，越低越好；平台另报 NASA 分数 | hidden=32，lr=0.002，batch=256 |

B 不是历史三分类任务。C 的 NASA 分数由平台报告，本地训练不冒充该结果。

## 预测

SDK 会逐行调用 `predict()` 并负责 flush。模型从 `CONTEST_ARTIFACT_PATH` 指定的选中检查点加载；本地开发缺少该变量时才回退到 `model_dir/checkpoint.npz`。进程内缓存模型，`/model` 只读，不读取标签。

分类返回六个不重复标签及 0–1 分数；回归返回有限的非负 `value`。

## 本地检查

在 Windows 开发环境安装依赖和随附 SDK：

```powershell
cd d:\信我全队\纯agent\harness
py -m pip install -r requirements.txt
py -m pip install ..\contest-harness-sdk-1.0.5
py harness.py describe
py -m pytest -q
```

SDK 自身离线协议测试：

```powershell
cd d:\信我全队\纯agent\contest-harness-sdk-1.0.5
py -m unittest tests.test_sdk tests.test_contract_regressions tests.test_transport_regressions -v
```

这些测试使用宿主替身，不调用真实模型，也不代表正式比赛得分。真实成绩和 `current_validation` 的具体内容仍需在官方平台验证。

## 离线知识库（构建期爬虫 → 镜像 → 运行期检索）

爬虫只在**打包前**运行，比赛镜像内不联网：

```powershell
cd d:\信我全队\纯agent\harness
py tools\crawl_knowledge.py --list      # 查看采集清单
py tools\crawl_knowledge.py             # 抓取并生成 knowledge_base/corpus + manifest.json
py -m knowledge_base.retriever "bearing remaining useful life" --task B --k 3
py -m knowledge_base.retriever --stats  # 源数、分块数、语料摘要
```

- 采集清单固定在 `knowledge_base/sources.json`，每个来源记录任务标签、URL、抓取时间与 sha256（`knowledge_base/manifest.json`）。
- `knowledge_base/corpus/*.txt` 与 `retriever.py` 随 `/app` 一起进镜像；检索是纯 Python BM25，只读本地文件。
- 每轮 `train()` 在调用 `rnd.model()` 前按任务与漂移幅度生成检索词，取最多 3 条证据放进请求的 `reference_notes`（≤1100 字符），并把来源 id、语料摘要写进 `configuration.knowledge_sources/knowledge_digest` 和 `decision.json`。
- 知识库缺失或检索异常时静默退化为空证据，提交行为与未接入时完全一致。
- 模型回复必须命中超参白名单，否则本轮直接报错失败；没有确定性回退。

### 本地十轮冒烟（假平台，三线统一入口）

```powershell
py tools\local_platform\run_all.py --app . --out outputs\local_10 --hidden
```

- 一条命令把 A/B/C 各跑 10 轮，与官方口径一致：`configuration` 带 plan（trials）、取舍、`prompt_channel/prompt_version/prompt_sha256`、`model_call_ids`；每轮最多提交一个候选（被选中的那条试验）、只回公开片一个标量。
- 本地替身与官方平台的两处差异：选 `parent` / skip 的轮次不提交候选，回执里没有 `artifact_id`；本地替身会剥掉模型回复的 Markdown 代码围栏（官方不会），剥过时回执的 `model_calls[].fenced` 为 true，应视为格式错误。每次模型调用的原始回复正文落在回执的 `model_calls[].text`。
- `--hidden`：本地隐藏代理只在每条线第 10 轮结束后各评一次（经 `tools/freeze_eval.py`），中途不评；`--rounds` 不是 10 时拒绝评隐藏。数字只作事后诊断，不参与任何选择。
- 需要 `PYTRIO_API_KEY` 才会真正调用模型；没有 key 时回复为空，本轮按无效回复直接失败。起点包目录可用 `CONTEST_PKG_ROOT` 或 `--pkg` 指定。
- 结束后写 `outputs\local_10\summary.json`（每轮公开标量、是否采纳、最终被选中的产物及其公开指标、隐藏代理结果）。

### 实验账本

- 每轮提交结束，结局追加到 state 工作区的 `experiments.jsonl`（随 `rounds.jsonl`、`latest.json` 一起 `save_state`）：数据线、轮次、决策、agent 取舍、被选中的产物、父/候选公开标量、`prompt_version`、`model_call_id`。平台 `/app` 只读，所以账本只写 state 工作区。
- 下一轮请求带上本线最近 5 轮的 `ledger_outcomes`，都是平台已回过的公开标量；账本只记录、不参与选择。
- `run_all.py` 结束后把三线 state 里的逐轮账本并入仓库 `state/experiments.jsonl`（同一轮只留一条），供提示词自进化的触发指纹使用。

### 提交提示词自进化（`prompts/submission/<line>/`，按线独立、自动晋升与回滚）

门禁只作用于**提示词版本**，不是逐轮决策的闸门：每轮试哪些配置、最终选哪个产物，仍完全由 agent 决定。

提示词按数据线分目录，因为 A、B、C 是三个不同的领域：

```
prompts/submission/A/     manifest.json（channel=submission, line=A）+ v1.md + sources.json
prompts/submission/B/     同上
prompts/submission/C/     同上
```

每份 `v1.md` 是从原合并版 v3 原样搬入的公共段落 + 本线专属段落，未改写内容。三线的注册表、门禁、晋升、回滚、触发指纹与报告互相独立：某条线的失败只改这条线的提示词，别的线新跑一轮或重建基准不会让这条线重跑。

```powershell
py tools\build_submission_bench.py --line A          # 建基准（A/B/C 各跑一次；可加 --rounds 1,2 分片）
py tools\build_submission_bench.py --line B --rounds 0   # 只合并成 bench.jsonl + manifest.json
py tools\evolve_prompts.py --channel submission       # 有变化才跑；A/B/C 依次各跑一遍
py tools\evolve_prompts.py --channel submission --line A     # 只进化 A 线
                                                           # --force 忽略触发指纹，--offline 只做质检
py tools\evolve_prompts.py --channel decision         # 原有 decision 通道不变
py tools\evolve_prompts.py --channel submission --line A --score-versions v1,v2   # 只打分不进化：不改 active、不消费触发（--eval-size 0 = 全部 dev）
```

`--score-versions` 把本线已登记的版本各自在 dev 切片上回放打分，报告写到 `state/prompt_evolution/submission_score-<时间>-<line>.json`，不写注册表。手工登记、绕过门禁的版本用它拿一个可比较的读数；分数低只说明在这批父状态上取舍欠佳，不等于内容错。

**基准**（`benchmarks/submission/bench.jsonl`）。对本地十轮链上的每个父检查点（`outputs/raw_agent_10_{A,B,C}`，30 个父状态），把白名单内每种配置从父检查点续训到最大轮数，记逐 epoch 的公开验证主指标曲线。续训是逐 epoch 的确定性循环，所以一条曲线能折算出该配置下全部（轮数 × `selection=best|last`）档位的结局；构建时每种配置抽两条直接跑一遍核对，偏差不为 0 即中止。

- 覆盖范围：A 117 条曲线（9 种 lr × batch × [不调 + 12 组 `class_weight_factor`]），B 54 条，C 9 条。全 1 的系数向量映射到不调那条曲线。
- 不覆盖：`hidden` 扩宽试验。回放里遇到扩宽试验的记录记为无法评分，按未命中计入命中率，并在 `unscored_hidden` 里单独报数量。
- 每条记录带 `space_sha256`（白名单、默认值、取档方式、轮内预算、可选字段的指纹）。决策空间一变，`load_bench()` 拒绝加载旧基准，必须重建；要改空间先重建基准再跑进化。
- 每条线按父状态 id 哈希确定性抽 20% 进 test，全程封存；每条线的 dev 再切出评估切片（缺省 5 条），切片外的 dev 只用来挖统计。
- 扩基准：再跑一条本地十轮链（`py tools\local_platform\run_all.py --app . --out outputs\chain2_10 --rounds 10`）后，用 `--chain 2 --run outputs\chain2_10` 构建并合并进来。第二条链的 id 带链号（`sub-C2-r01`）、与第一条链不撞，test 划分按链独立抽取；同一父检查点（起点包、连续 skip 的轮次）的曲线直接复用，不重复续训。

**回放与评分**。请求体与 `contest_submission.train` 发给模型的完全一致：`_plan_request` → 试验结局用基准曲线折算 → `_select_request`，两次回复都按生产口径严格校验（`_plan` / `_selection`）。按 agent 最终取舍的公开指标计分：

- `best_rate`：拿到该父状态下最优取舍（含保持父产物、选回既有产物）的比例；
- `utility_mean`：归一化收益，1 = 最优取舍，0 = 最差选择。

**失败聚类**（按损失排序）：该训练却 skip（`skip_miss`）、该采用却回滚（`false_rollback`）、采用了更差的候选（`false_adopt`）、取舍没错但方案没覆盖最优档位（`epochs_off` / `learning_rate_off` / `batch_size_off` / `target_cap_off` / `group_balanced_off` / `class_weight_factor_off` / `selection_off`）、格式错误（`schema_error`）。

**分级编辑**（同类失败每被拒一次升一级，三级用尽记"到顶"）：

- L0 末段追加一条判据；
- L1 把依据改成前置的决策程序；
- L2 注入切片外 dev 的反事实统计（该线至少 3 个父状态才写，否则不拿一两个状态当规律）。

**晋升门禁**（候选与当前 active 在同一 dev 切片比较）：`best_rate` +≥5pt 且 `utility_mean` 不降，或 `utility_mean` +≥0.05 且 `best_rate` 不降；schema 错误不增、无法评分的记录不增、方案阶段 tokens/决策 ≤1.2×（取舍阶段不计）。**样本门槛**：至少 3 条 dev 记录翻转、触发编辑的失败聚类至少 2 条；只翻转 1 条的登记为 `lead`（候选池线索），不改 active。通过即登记并自动设为 active；不通过登记为 rejected，active 不变，依据不绑定。test 切片不参与任何选择。

**提示词分层与静态门禁**（`tools/prompt_gate.py`，格式 `harness.prompt-gate.v2`，规则版本 `g2`）：

- **内核（不可改）**：输出协议与字段、每线超参空间与值域、规则红线（隐藏片只在第 10 轮评、每轮一个产物、不得编造数字、不改随机种子）、十轮闭环与 parent 回退。由契约生成，用 `<!-- KERNEL:BEGIN/END -->` 包裹，sha256 锁进每线 manifest 的 `kernel`，运行时由 `contest_submission.compose_prompt` 拼在版本正文前面；版本正文出现内核标记即整版拒绝。
- **线别硬约束（二级）**：manifest 的 `constraints` 与 `ALLOWED` 对齐，默认不动；重锁要 `--confirm-constraints` 留二次确认记录；候选写出域外取值直接拒。
- **其余可改**：新增的结论句要带作用域与依据（`依据：文件#字段；适用：某线；范围：设置`）；替换旧结论必须删旧句，不能追加矛盾句。
- **删句登记**：替换旧结论时，候选里消失的带结论旧句必须在该版本 metrics 的 `supersedes` 里逐句列出并写 `invalid_reason`（旧结论为什么失效）；无声删掉判 `unjustified_removal`，列了旧句但没写原因判 `missing_invalid_reason`。`supersedes` 与 `invalid_reason` 从版本 metrics 里读，矛盾检查只跟保留下来的旧句比。
- 静态规则：数字必须能在 `outputs/space_probe`、提交基准、实验账本、契约值域或已登记的分数里按小数位对上；没有枚举覆盖证据不许写"都/一律/从不/全部/所有/任何"；同字段上"单向断言 vs 互有胜负"算冲突；被新句覆盖的实测反例自动写入 `counter_evidence`，下一轮进化先读它，复述已否证的断言直接拒。
- 反例有两个来源：提交基准 dev 切片的 `gold`（新句给某字段排了推荐取值时，列出最优取值不在其内的父状态，覆盖学习率、续训轮数、批大小、截顶；写成区间如"4–8 轮"会展开比较）与 `outputs/space_probe/class_weights.json`（类别权重）。test 切片不参与。
- **规则锁**：规则本身也版本化，sha256 落在 `state/prompt_evolution/gate_rules.json`，变化要用 `--confirm-rules` 重锁并留二次确认记录（旧锁进 `history`）。规则 sha 与锁不一致又没确认时，进化在消费触发之前中止（`status=blocked`，不评估、不编辑、不改 active）。
- **切换 active 要凭据**（`tools/prompt_registry.py`）：`activate()` 必须带 `{version, source, approved_by, approval, reason}`，`version` 与目标版本一致、`approved_by`/`approval` 非空，缺一项拒绝；`source` 区分 `auto`（门禁自动晋升）、`manual`（人工批准）、`rollback`（复验/引证失败回退）。冻结期（`state/prompt_evolution/evolve_freeze.json`）只放行 `rollback`，否则复验该退的退不了。凭据写进该版本 `metrics.activation` 与知识账本（`action=prompt_activation`），可反查是谁、凭什么来源切的。
- **token 口径**：`tokens/决策` 只算方案阶段（plan）的 token，在方案阶段结束时打点；取舍阶段多一次调用（skip 只调一次、做试验调两次），与提示词长短无关，不计入。旧缓存没有 `plan_tokens` 的条目作废重算。

```powershell
py tools\prompt_gate.py kernel --line A              # 生成/校验内核与线别约束（写进 manifest，不动 active）
py tools\prompt_gate.py rules                        # 校验门禁规则版本与锁
py tools\prompt_gate.py recheck --line A --version v4-g2 [--no-apply]   # 按新门禁重审一个版本
py tools\prompt_gate.py audit --line B               # 逐条核对本线所有进化候选，不改 active
```

**检查点复验**：每次采纳在 metrics 里登记 `verification`（条件、采纳时基线、切片 id）。下一次该线进化开跑时，用现有基准与回放在同一批父状态上复验；条件不成立自动退回 parent，把失效原因与反例写进该版本记录与账本。手工重审用上面的 `recheck`，不成立同样退回 parent 并解绑依据。

**回滚**：每次进化末端跑引证质检（`tools/verify_prompt_sources.py`，复算每条依据的语料 sha 与关键词）。本轮有采纳而引证不成立时，本线 active 自动回滚到本轮起点，并解除被回滚版本的依据绑定。全部结论写 `state/knowledge_ledger.jsonl`（带 `line`），每条线的报告在 `state/prompt_evolution/submission_latest-<line>.json`、`submission_gen-NN-<line>.json`、`sources_submission-<line>.json`；提示词版本只增不改（禁止原地改）。

**触发**：本线提交账本（`stage=submission_round` 且 `dataset_key` 等于本线的行）、检索库、本线基准记录、本线 active 版本任一变化才重跑，指纹落在 `trigger_submission-<line>.json`；没变化直接跳过，零模型调用。

## 上游算法移植与第三方集成（可选增强）

比赛镜像只读离线，不能 `import` 上游包。因此三个上游仓库的核心算法**重写**进 `harness/`，
每个文件头部都有 PROVENANCE 注明上游仓库与源文件；源码本身留在 `../upstream/`（不进本仓库）。

| 本地模块 | 上游 | 移植内容 |
|---|---|---|
| `harness/solution_tree.py` | WecoAI/aideml `aide/journal.py` | 方案树 Node/Journal、draft→debug→greedy 搜索目标 |
| `harness/lesson_bank.py` | Leeroo-AI/kapso `learning/bank.py`+`retriever.py` | 卡片账本、validity/boundary/coverage 可复算置信度、生命周期 |
| `harness/evolve.py` | OpenEvolve `openevolve/database.py` | MAP-Elites 特征网格、岛屿种群、精英 archive、三路父代采样、迁移 |
| `harness/integrations/drift_backends.py` | Evidently / NannyML / alibi-detect | 三路漂移交叉验证（无库时 numpy MMD 兜底并标注） |
| `harness/integrations/tracking.py` | Langfuse / inspect_ai | span 级计量与标准化 eval |
| `harness/integrations/repro.py` | DVC | 数据/流水线版本化（子进程调用） |
| `harness/integrations/bench.py` | MLE-bench 契约 | `prepare/grade` 语义的内部基准（漂移分类、C-MAPSS RUL） |
| `harness/integrations/finetune.py` | LlamaFactory | 参考集导出 SFT jsonl + LoRA YAML + 可选真拉起 |
| `harness/agent/` | WecoAI/aideml `aide/agent.py` | 编码 agent：受限工具、方案树 draft/debug/improve、max_debug_depth、经验注入 |
| `harness/llm.py`（pytrio 分支） | PyTRIO SDK | 官方千问 SamplingClient 后端，失败降级规则模式并记 token |
| `harness/integrations/pytrio_sft.py` | PyTRIO SDK | 运行轨迹 → LoRA SFT → `save_weights_for_sampler` 的 `trio://` 权重 |

查看与验证：

```powershell
cd d:\信我全队\纯agent\harness
py -m harness.cli integrations      # 各库真可用性 + 版本
py -m harness.cli lessons           # Kapso 经验库索引/探针队列
py -m harness.cli evolve            # 岛屿种群 archive 与精英
py -m harness.cli bench --task synthetic-drift
py -m harness.cli inspect-eval      # 离线 mockllm 标准化 eval
py -m harness.cli finetune          # 生成 SFT 数据与配置（--train 才真跑）
```

已知环境限制（如实降级，不静默假装成功）：

- **alibi-detect**：本机 Windows 应用控制策略拦截 `numba` 的 pyd，无法导入；`alibi_mmd` 自动改用 numpy MMD，状态标 `fallback-numpy`。
- **DVC**：`pygit2` 同样被策略拦截，初始化走 `dvc init --no-scm`；数据/流水线版本照常可用，只是没有 git 后端。
- **LlamaFactory**：已装 0.9.5，默认只 `dry-run` 生成配置；真正训练需要 GPU 与基座模型权重。

## 比赛提交物（对应 pytrio.com/dashboard 表单）

| 表单字段 | 本项目取值 |
|---|---|
| 模型类型 | 持久化 Sampler 微调权重（LoRA on `Qwen/Qwen3.8-27B`） |
| 完整 Sampler 权重路径 | `trio://run_dqxf1z0szhqp/sampler_weights/qwen-log-v2` |
| 训练记录 | 训练结果落 `state/pytrio_sft/result.json`（含 samples/steps/tokens/loss/耗时/来源）；实验记录 `state/experiments.jsonl` |
| Harness 镜像 | `scripts/build_image.ps1` 构建 linux/amd64 镜像并 `docker save` 成单个未压缩 tar |
| 源码仓库 | 本仓库根目录（需先配置远端后填写 URL） |
| PyTRIO API Key | 只从环境变量 `PYTRIO_API_KEY` 读取，不写入源码/镜像/训练记录 |
| 作品文档 | 本 README |

离线环境说明：比赛测评不联网，模型调用只允许 PyTRIO 官方千问。
因此 `config/pytrio.yaml` 把 `llm.mode` 固定为 `pytrio`，知识库检索只读镜像内本地语料。

构建镜像（需 Docker Desktop 运行中）：

```powershell
cd d:\信我全队\纯agent\harness
powershell -ExecutionPolicy Bypass -File scripts\build_image.ps1
docker run --rm industrial-harness:1.0 describe
```

模型层与代码层的自迭代入口：

```powershell
py -m harness.cli --config config/pytrio.yaml pytrio-check --query   # SDK/Key/可用模型
py -m harness.cli --config config/pytrio.yaml sft-pytrio             # 只构建语料 + 估算，不花额度
py -m harness.cli --config config/pytrio.yaml sft-pytrio --go --yes-spend   # 真训练（会消耗额度）
py -m harness.cli --config config/pytrio.yaml agent --task "修复 tests/test_detectors.py 的失败" \
    --workdir state/agent_ws --eval-cmd "py -m pytest -q tests/test_detectors.py"
```

## 旧 CSV 开发闭环

以下命令只运行原有合成 CSV/sklearn 演示，不会执行官方 SDK 续训：

```powershell
cd d:\信我全队\纯agent\harness
py -m harness init-data --n 6000 --shards 6
py -m harness run --cycles 4
py -m harness status
```

相关实现仍位于 `harness/` 包；原有 `state/`、`artifacts/` 和 `data/` 仅属于该开发演示，不要作为比赛产物上传。
