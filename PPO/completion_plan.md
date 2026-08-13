# PPO 与 SAC 实验任务完成计划

本文档根据 `main.pdf` 的任务要求整理，目标是把实现、实验、分析和最终报告拆成可执行的工作块，并明确哪些工作可以并行。

## 1. 任务目标与最终交付物

最终需要完成以下交付物：

1. 补全代码：
   - `rlfromscratch/algorithm/ppo.py`
     - `_update_with_minibatch`
     - `_update_policy`
   - `rlfromscratch/algorithm/sac.py`
     - `_update_policy`
2. 跑通 PPO 与 SAC 在 MuJoCo 环境上的实验：
   - 至少选择 3 个环境，建议优先使用 `Hopper-v5`、`Walker2d-v5`、`HalfCheetah-v5`。
   - 每组实验运行 1 到 3 个随机种子，建议正式结果使用 `seed=0/1/2`。
3. 完成 PPO implementation details 消融：
   - 至少选择 3 个实现细节。
   - 建议优先选择 `obs_norm`、`return_scaling`、`advan_norm`，因为它们和 PDF 表格直接对应，解释也清晰。
4. 完成 SAC fixed temperature 消融：
   - 设置 `learn_temp=false`。
   - 测试 `alpha` 或 `init_temp` 取值 `{0.05, 0.1, 0.2, 0.5, 1.0}`。
5. 生成图表和表格：
   - PPO 基础 reward 曲线。
   - PPO implementation details 消融曲线。
   - SAC 基础 reward 曲线。
   - SAC temperature 消融曲线。
   - 平均回报、方差、关键超参数表。
6. 完成实验报告：
   - PPO 代码实现解释。
   - PPO 关键公式解释。
   - PPO 实验设置与结果分析。
   - SAC 代码实现解释。
   - SAC 策略目标推导。
   - SAC 实验设置与结果分析。
   - PPO 与 SAC 对比。
   - 总结与反思。

## 2. 总体依赖关系

关键路径如下：

```text
阅读任务与代码
  -> 实现 PPO / SAC
  -> 单元级和短跑验证
  -> 基础实验
  -> 消融实验
  -> 日志整理与画图
  -> 报告填表、写分析、编译检查
```

其中：

- PPO 实现阻塞 PPO 所有实验。
- SAC 实现阻塞 SAC 所有实验。
- 基础实验结果会影响消融实验的 baseline 选择。
- 图表和最终分析必须等实验日志产生后才能完成。
- 理论推导和报告框架可以提前写，不必等实验结束。

## 3. 并行性总览

| 工作块 | 是否可并行 | 可并行对象 | 依赖 | 备注 |
|---|---:|---|---|---|
| 任务拆解与报告大纲 | 可以 | 环境检查、代码阅读 | 无 | 先完成能减少返工 |
| 环境安装与依赖检查 | 可以 | 代码阅读、理论推导 | 无 | 训练前必须完成 |
| PPO 代码实现 | 可以 | SAC 代码实现、报告理论部分 | 代码阅读 | 主要写 `ppo.py` |
| SAC 代码实现 | 可以 | PPO 代码实现、报告理论部分 | 代码阅读 | 主要写 `sac.py` |
| PPO smoke test | 部分可以 | SAC smoke test | PPO 实现完成 | 每个算法各自独立 |
| SAC smoke test | 部分可以 | PPO smoke test | SAC 实现完成 | 每个算法各自独立 |
| PPO 基础实验 | 可以 | SAC 基础实验、PPO 不同环境/种子 | PPO smoke test 通过 | 受 GPU/CPU 资源限制 |
| SAC 基础实验 | 可以 | PPO 基础实验、SAC 不同环境/种子 | SAC smoke test 通过 | SAC 训练步数通常更长 |
| PPO 消融实验 | 可以 | 各实现细节、各环境、各种子 | PPO baseline 配置确定 | 最好每次只改一个变量 |
| SAC temperature 消融 | 可以 | 各 temperature、各环境、各种子 | SAC smoke test 通过 | `learn_temp=false` 必须固定 |
| 日志解析脚本 | 可以 | 长时间训练 | 了解日志格式 | 最终汇总等训练结束 |
| 画图与表格 | 部分可以 | 报告理论写作 | 日志产生 | 模板可提前做 |
| 代码解释写作 | 部分可以 | 实验运行 | 对最终实现稳定后 | 需和实际代码一致 |
| 实验结果分析 | 不可完全并行 | 无 | 图表完成 | 属于后置任务 |
| 最终报告整合与编译 | 不可完全并行 | 无 | 所有内容完成 | 最后统一检查 |

## 4. 第 0 阶段：读题与代码盘点

目标：确认任务边界，避免实验跑完后发现报告缺项。

需要完成：

1. 阅读 `main.pdf` 和同目录 `main.tex`，确认章节要求。
2. 盘点代码 TODO：
   - `rlfromscratch/algorithm/ppo.py`
   - `rlfromscratch/algorithm/sac.py`
3. 盘点配置与脚本：
   - `rlfromscratch/config/algorithm/ppo.yaml`
   - `rlfromscratch/config/algorithm/sac.yaml`
   - `rlfromscratch/scripts/ppo_mujoco.sh`
   - `rlfromscratch/scripts/sac_mujoco.sh`
4. 确认日志输出：
   - `outputs/<experiment_name>/<timestamp>/`
   - 建议正式训练打开 `use_tensorboard=true`，`use_swanlab` 视网络情况决定。

并行性：

- 可与环境安装并行。
- 可与 PPO/SAC 公式推导初稿并行。
- 不应与正式实验并行，因为实验配置还没有确认。

## 5. 第 1 阶段：环境与最小运行检查

目标：确认 Python、PyTorch、Gymnasium、MuJoCo、日志依赖可用。

建议检查项：

```powershell
cd C:\coding\py\RL\PPO\rlfromscratch
python --version
python -c "import torch, gymnasium; print(torch.__version__); print(gymnasium.__version__)"
python -c "import gymnasium as gym; env=gym.make('Hopper-v5'); print(env.observation_space, env.action_space); env.close()"
```

如果 MuJoCo 环境不可用，优先修复环境，不要先改训练逻辑。

并行性：

- 可与代码阅读、报告理论大纲并行。
- 阻塞所有真实训练实验。

## 6. 第 2 阶段：PPO 实现计划

目标：补全 `rlfromscratch/algorithm/ppo.py`，并能通过短跑验证。

### 6.1 `_update_with_minibatch`

实现内容：

1. 用当前 policy 对 `states/actions` 重新计算 `new_log_probs` 和 entropy。
2. 计算 ratio：

   ```text
   ratio = exp(new_log_probs - old_log_probs)
   ```

3. 构造 clipped surrogate：

   ```text
   surr1 = ratio * advantages
   surr2 = clip(ratio, 1 - eps_clip, 1 + eps_clip) * advantages
   actor_loss = -mean(min(surr1, surr2))
   ```

4. 用 `self.agent.get_value(states)` 计算 critic value。
5. 实现 value clipping：

   ```text
   clipped_value = old_values + clamp(value - old_values, -value_clip, value_clip)
   critic_loss = max(MSE(value, returns), MSE(clipped_value, returns))
   ```

6. 加入 entropy regularization：

   ```text
   total_loss = actor_loss + value_coef * critic_loss - entropy_coef * entropy
   ```

7. 反向传播、可选 gradient clipping、optimizer step。
8. 返回训练指标：
   - actor loss
   - critic loss
   - entropy
   - total loss
   - approx KL 或 ratio 均值
   - clip fraction
   - value mean

### 6.2 `_update_policy`

实现内容：

1. 创建 `Result("train")`。
2. 根据 `collect_traj` 分支计算 returns、advantages、old values：
   - `collect_traj=true`：使用 `compute_advantages_from_traj()`，并用 mask 去除 padding。
   - `collect_traj=false`：使用 `compute_advantages_from_rollout()`，rollout buffer 是固定步数采样，不需要 padding mask。
3. 展平环境维度和时间维度。
4. 转成 torch tensor，并放到 `self.device`。
5. 如果 `advan_norm=true`，做 advantage normalization：

   ```text
   advantages = (advantages - mean) / (std + eps)
   ```

6. 按 `update_epochs` 重复打乱样本。
7. 按 `minibatch_size` 切 minibatch，调用 `_update_with_minibatch`。
8. 汇总指标，更新 scheduler，递增 `gradient_step`。

并行性：

- PPO 实现可以和 SAC 实现并行，因为主要修改不同文件。
- `_update_with_minibatch` 与 `_update_policy` 不完全独立，建议同一人负责，避免接口不一致。
- PPO 实现完成前，PPO 实验不可开始。

## 7. 第 3 阶段：SAC 实现计划

目标：补全 `rlfromscratch/algorithm/sac.py`，并能通过短跑验证。

实现内容：

1. 设置 agent 为 train mode，创建 `Result("train")`。
2. 从 replay buffer 采样 batch：
   - states
   - actions
   - rewards
   - dones
   - next states
   - n-step gamma 或等价折扣项
3. 计算 temperature：

   ```text
   alpha = exp(log_temp)
   ```

   如果 `update_log_temp=false`，也要保证 fixed temperature 使用 `init_temp` 对应的值。

4. soft Bellman target：

   ```text
   next_action, next_log_prob = current_policy(next_state)
   target_q = min(target_q1, target_q2)
   y = reward + gamma * (1 - done) * (target_q - alpha * next_log_prob)
   ```

5. critic 更新：

   ```text
   critic_loss = MSE(q1, y) + MSE(q2, y)
   ```

6. actor 更新：

   ```text
   new_action, log_prob = current_policy(state)
   actor_loss = mean(alpha * log_prob - min(q1, q2))
   ```

7. 如果 `learn_temp=true`，更新 temperature：

   ```text
   temp_loss = -log_temp * (log_prob + target_entropy).detach()
   ```

8. 按 `target_update_interval` 更新 target network。
9. 记录指标：
   - critic loss
   - actor loss
   - entropy 或 `-log_prob`
   - alpha
   - Q value
   - TD error
10. 递增 `gradient_step` 并返回 Result。

并行性：

- SAC 实现可以和 PPO 实现并行。
- SAC 的 critic、actor、temperature、target update 在同一次 update 中相互依赖，不建议拆给多人分别改同一个文件。
- SAC 实现完成前，SAC 实验和 temperature 消融不可开始。

## 8. 第 4 阶段：短跑验证

目标：在正式长跑前发现 shape、device、NaN、日志和环境问题。

建议命令：

```powershell
cd C:\coding\py\RL\PPO\rlfromscratch

python run_ppo.py algorithm=ppo env=mujoco env.name=Hopper-v5 total_epoch=3 interact_per_epoch=16 algorithm.update_epochs=1 algorithm.minibatch_size=16 use_swanlab=false use_tensorboard=true train_log_interval=1 test_interval=2 seed=0

python run_sac.py algorithm=sac env=mujoco env.name=Hopper-v5 total_epoch=200 start_train_step=20 interact_per_epoch=1 update_step_per_epoch=1 use_swanlab=false use_tensorboard=true train_log_interval=20 test_interval=100 seed=0
```

验收标准：

- 没有 `NotImplementedError`。
- 没有 NaN loss。
- PPO ratio、entropy、critic loss、reward 能被记录。
- SAC actor loss、critic loss、entropy、alpha、Q value 能被记录。
- `outputs/` 下产生日志。

并行性：

- PPO smoke test 和 SAC smoke test 可以并行，前提是两份代码都已实现。
- 如果只有一块 GPU，建议先串行短跑，避免日志和错误混在一起。

## 9. 第 5 阶段：PPO 基础实验

建议选择 3 个环境：

| 环境 | 推荐原因 | 风险 |
|---|---|---|
| `Hopper-v5` | 训练较快，适合作为实现正确性参照 | 对 early termination 比较敏感 |
| `Walker2d-v5` | 难度中等，能体现稳定性 | 方差可能较大 |
| `HalfCheetah-v5` | 常见连续控制 benchmark，通常训练较平滑 | reward scale 与 action bound 影响明显 |

建议基础配置：

| 环境 | Seed | total_epoch | interact_per_epoch | update_epochs | minibatch_size | 关键设置 |
|---|---|---:|---:|---:|---:|---|
| `Hopper-v5` | 0/1/2 | 1500 | 256 | 5 | 256 | `obs_norm=true`, `return_scaling=true`, `lr_decay=true` |
| `Walker2d-v5` | 0/1/2 | 1500 | 256 | 5 | 256 | `obs_norm=true`, `return_scaling=true`, `lr_decay=true` |
| `HalfCheetah-v5` | 0/1/2 | 3000 | 128 | 5 | 256 | `obs_norm=true`, `rescale=true`, `return_scaling=false` |

并行性：

- 三个环境可以并行。
- 同一环境的三个 seed 可以并行。
- 如果 GPU 不够，优先顺序是：`Hopper-v5 seed=0`，`HalfCheetah-v5 seed=0`，`Walker2d-v5 seed=0`，确认曲线正常后再补 seed 1/2。

## 10. 第 6 阶段：PPO implementation details 消融

最小可交付方案：

1. 固定一个代表环境，例如 `Hopper-v5` 或 `HalfCheetah-v5`。
2. 固定除被测细节外的全部超参数。
3. 对 3 个 implementation details 做 A/B 对照。
4. 每组至少跑 `seed=0`，资源允许时补 `seed=1/2`。

推荐消融：

| 细节 | Baseline | Ablation | 需要回答的分析角度 |
|---|---|---|---|
| `obs_norm` | `env.obs_norm=true` | `env.obs_norm=false` | 状态尺度、梯度稳定性、环境状态维度差异 |
| `return_scaling` | `algorithm.return_scaling=true` | `algorithm.return_scaling=false` | value target 尺度、critic loss、优势估计稳定性 |
| `advan_norm` | `algorithm.advan_norm=true` | `algorithm.advan_norm=false` | 策略梯度尺度、是否改变梯度方向、训练方差 |

增强方案：

- 如果时间充足，再补 `lr_decay`、`use_value_clip`、`use_grad_clip`、`log_clip_stabilize`。
- 对表现差异最大的 1 到 2 个细节扩展到三个环境，增强“是否跨环境一致”的分析。

并行性：

- 每个 implementation detail 的 A/B 实验可以并行。
- 不同 seed 可以并行。
- 同一个 detail 的 baseline 与 ablation 可以并行，但必须使用相同环境和相同 seed。
- 分析写作要等至少一组曲线完成后再定稿。

## 11. 第 7 阶段：SAC 基础实验

建议基础配置：

| 环境 | Seed | total_epoch | buffer_size | batch_size | init_temp | learn_temp | target_update_tau |
|---|---|---:|---:|---:|---:|---|---:|
| `Hopper-v5` | 0/1/2 | 1500000 | 1000000 | 256 | 0.2 | false | 0.005 |
| `Walker2d-v5` | 0/1/2 | 1500000 | 1000000 | 256 | 0.2 | false | 0.005 |
| `HalfCheetah-v5` | 0/1/2 | 1500000 | 1000000 | 256 | 0.2 | false | 0.005 |

可选扩展：

- `Ant-v5`：用于更复杂动作空间对比。
- `Humanoid-v5`：训练成本高，除非有足够算力，否则不作为最低交付核心。

并行性：

- 三个环境可以并行。
- 三个 seed 可以并行。
- SAC 和 PPO 基础实验可以并行，但要注意 GPU 占用和日志目录命名。

## 12. 第 8 阶段：SAC fixed temperature 消融

实验设置：

- 固定 `learn_temp=false`。
- 修改 `algorithm.init_temp`：

```text
0.05, 0.1, 0.2, 0.5, 1.0
```

推荐执行策略：

1. 第一轮：三个环境分别跑 `seed=0` 的五个 alpha。
2. 第二轮：根据第一轮结果，对差异明显的环境补 `seed=1/2`。
3. 如果算力充足，直接跑完整矩阵：

   ```text
   3 environments * 5 alpha values * 3 seeds = 45 runs
   ```

分析重点：

- 小 alpha：探索弱，可能更快利用已有好动作，但更容易陷入局部最优。
- 大 alpha：探索强，entropy 高，但可能牺牲短期 reward，训练不稳定。
- 不同环境敏感度：
  - 动作维度越高，temperature 对策略随机性的影响越明显。
  - reward scale 不同会改变 `alpha * log_pi` 与 Q 值项的相对权重。
  - 稀疏或局部最优明显的环境更依赖探索。

并行性：

- 不同 alpha 可以并行。
- 不同环境可以并行。
- 不同 seed 可以并行。
- 最终结论需要等同一环境的 alpha 曲线汇总后再写。

## 13. 第 9 阶段：日志整理与画图

目标：把训练日志转成报告能直接使用的曲线和表格。

需要整理的指标：

PPO：

- reward mean
- actor loss
- critic loss
- entropy
- ratio mean 或 approx KL
- clip fraction
- value loss
- advantage mean/std

SAC：

- reward mean
- critic loss
- actor loss
- entropy
- alpha
- Q value
- TD error

建议输出：

```text
figures/ppo_baseline_rewards.png
figures/ppo_ablation_rewards.png
figures/sac_baseline_rewards.png
figures/sac_temperature_rewards.png
tables/ppo_baseline_summary.csv
tables/ppo_ablation_summary.csv
tables/sac_baseline_summary.csv
tables/sac_temperature_summary.csv
```

并行性：

- 日志解析脚本可以在训练时提前写。
- 每个算法的图表可以独立制作。
- 最终均值/方差表依赖所有 seed 完成。

## 14. 第 10 阶段：报告写作映射

### PPO 报告内容

| PDF 小节 | 写作依赖 | 可并行情况 |
|---|---|---|
| 代码补全问答 | PPO 实现完成 | 可与 PPO 实验运行并行写初稿 |
| PPO 关键公式 | 理论资料和实现细节 | 可最早写 |
| PPO 实验设置 | 实验矩阵确定 | 可与实验运行并行 |
| PPO implementation details | 消融结果 | 初稿可先写，结论后补 |
| PPO 结果分析 | 曲线和表格 | 依赖实验完成 |

### SAC 报告内容

| PDF 小节 | 写作依赖 | 可并行情况 |
|---|---|---|
| 代码补全问答 | SAC 实现完成 | 可与 SAC 实验运行并行写初稿 |
| SAC 策略目标证明 | 理论资料和代码形式 | 可最早写 |
| SAC 实验设置 | 实验矩阵确定 | 可与实验运行并行 |
| Fixed temperature 分析 | 消融结果 | 初稿可先写，结论后补 |
| SAC 结果分析 | 曲线和表格 | 依赖实验完成 |

### PPO 与 SAC 对比

需要等两边至少有基础实验结果后再写，重点比较：

- on-policy 与 off-policy 的样本效率。
- clipped surrogate objective 与 maximum entropy objective 的稳定性来源。
- PPO entropy bonus 与 SAC entropy objective 的区别。
- 不同环境中最终性能与曲线方差的差异。

并行性：

- 理论对比可以提前写。
- 基于结果的判断必须等 PPO 和 SAC 曲线都完成。

## 15. 建议人员或进程分工

如果一个人完成：

1. 先实现 PPO 和 SAC。
2. 分别做短跑验证。
3. 同时启动 PPO/SAC 基础实验。
4. 训练时写理论部分和代码解释。
5. 基础实验正常后启动消融。
6. 最后集中画图和写结果分析。

如果多人或多进程完成：

| 角色 | 负责内容 | 写入文件 |
|---|---|---|
| A | PPO 实现与 PPO 代码解释 | `ppo.py`、报告 PPO 部分 |
| B | SAC 实现与 SAC 代码解释 | `sac.py`、报告 SAC 部分 |
| C | 实验调度与日志管理 | scripts、outputs、表格 |
| D | 理论推导与报告整合 | `main.tex` 或最终报告文档 |

注意：

- A 和 B 可以并行，但不要同时改共享的 `agent/`、`memory/`、`utils/`，除非提前约定接口。
- C 可以在 A/B smoke test 通过后立即启动实验。
- D 可以先写公式和框架，实验分析必须等 C 的图表。

## 16. 推荐时间线

| 阶段 | 工作 | 预计顺序 | 可并行项 |
|---|---|---:|---|
| Day 1 上午 | 读题、环境检查、代码接口梳理 | 1 | 理论大纲 |
| Day 1 下午 | PPO/SAC 实现 | 2 | 两个算法可并行 |
| Day 1 晚上 | smoke test 与 bug 修复 | 3 | PPO/SAC 短跑可并行 |
| Day 2 | 基础实验 seed=0，确认曲线 | 4 | 环境和算法可并行 |
| Day 3 | 补 seed=1/2，启动 PPO/SAC 消融 | 5 | 消融矩阵可并行 |
| Day 4 | 日志汇总、画图、填表 | 6 | PPO/SAC 图表可并行 |
| Day 5 | 完成报告分析与编译检查 | 7 | 基本需要串行整合 |

## 17. 风险与应对

| 风险 | 症状 | 应对 |
|---|---|---|
| PPO ratio 爆炸 | loss NaN，clip fraction 接近 1 | 检查 old log prob shape、advantage normalization、log clip |
| critic loss 过大 | value loss 持续上升 | 检查 return scaling、value clipping、reward scale |
| SAC Q 值发散 | Q value 极大或 NaN | 检查 target detach、min double Q、alpha 权重、done mask |
| SAC actor loss 异常 | entropy 快速塌缩或过高 | 检查 current policy 重采样、log prob tanh correction |
| MuJoCo 环境失败 | import 或 make env 报错 | 先修依赖，不跑长实验 |
| 日志缺指标 | 图表无法生成 | smoke test 阶段就检查 TensorBoard 或 SwanLab 记录 |
| 训练时间过长 | 无法跑满 3 seed | 先保留 3 环境 seed=0，再补关键实验 seed=1/2 |
| SwanLab 网络不稳 | 上传失败或卡住 | 保留 `use_tensorboard=true`，必要时 `use_swanlab=false` |

## 18. 最终验收清单

代码：

- [ ] `ppo.py` 无 TODO stub 和 `NotImplementedError`。
- [ ] `sac.py` 无 TODO stub 和 `NotImplementedError`。
- [ ] PPO smoke test 通过。
- [ ] SAC smoke test 通过。
- [ ] 关键 loss 和诊断指标均能记录。

实验：

- [ ] PPO 至少 3 个 MuJoCo 环境。
- [ ] SAC 至少 3 个 MuJoCo 环境。
- [ ] 每组 1 到 3 个 seed，正式报告注明 seed 数。
- [ ] PPO 至少 3 个 implementation details 消融。
- [ ] SAC 至少 5 个 fixed temperature 对比。

图表与表格：

- [ ] PPO 基础实验 reward 曲线。
- [ ] PPO 消融曲线和表格。
- [ ] SAC 基础实验 reward 曲线。
- [ ] SAC temperature 曲线和表格。
- [ ] 平均值和方差统计。

报告：

- [ ] PPO clipped surrogate objective 公式和 clip 解释。
- [ ] PPO entropy loss、mask、advantage normalization、total loss 解释。
- [ ] PPO 结果分析覆盖环境难度、implementation details、高方差或崩溃现象。
- [ ] SAC soft Bellman target、double critic、actor 重采样、temperature objective 解释。
- [ ] SAC 策略目标证明。
- [ ] SAC temperature 分析。
- [ ] PPO 与 SAC 对比。
- [ ] 总结与反思。
- [ ] 最终文档或 TeX 编译检查通过。

## 19. 最小可交付版本

如果时间或算力不足，按以下优先级压缩：

1. 必做：PPO/SAC 代码实现和 smoke test。
2. 必做：三个环境各跑 `seed=0` 的 PPO/SAC 基础实验。
3. 必做：PPO 三个 implementation details 在一个代表环境上做 A/B。
4. 必做：SAC 五个 temperature 在一个代表环境上做对比。
5. 加分：补 `seed=1/2`，并把最关键消融扩展到三个环境。
6. 加分：加入 `Ant-v5` 或 `Humanoid-v5`。

最低版本也必须在报告中明确说明：

- 使用了哪些环境。
- 每个实验用了几个 seed。
- 哪些曲线是单 seed，哪些是均值和方差。
- 消融实验每次只改变了哪一个变量。
