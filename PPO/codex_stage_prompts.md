# PPO 与 SAC 任务分阶段 Codex 提示词

本文档是给 Codex 使用的提示词库，参考当前 `PPO/` 文件夹、`main.pdf`、`main.tex` 和 `completion_plan.md` 编写。目标是让每个阶段都能独立交给 Codex 执行，尽量减少遗漏、返工和并行冲突。

使用方式：

1. 先阅读“全局提示词”，后续每个阶段都建议带上它。
2. 按“阶段依赖与并行表”决定哪些 Codex 会话可以同时开。
3. 每个阶段复制对应提示词给 Codex。
4. 如果多个 Codex 会话并行，必须严格遵守每个提示词中的“写入范围”。
5. 长训练任务建议单独开会话执行，并明确实验名、日志目录和 seed。

## 0. 全局提示词

适用范围：每一个阶段都建议附加。

是否可并行：可以作为所有阶段的公共前置说明。

写入范围：由各阶段单独规定。

```text
你是 Codex，在 Windows 工作区 C:\coding\py\RL 中协助完成 PPO/main.pdf 对应的强化学习实验任务。

请遵守以下全局要求：

1. 先读当前代码再做判断，不能只按通用 PPO/SAC 理论臆测实现。
2. 重点参考这些文件：
   - PPO/main.pdf
   - PPO/main.tex
   - PPO/completion_plan.md
   - PPO/rlfromscratch/algorithm/ppo.py
   - PPO/rlfromscratch/algorithm/sac.py
   - PPO/rlfromscratch/algorithm/baseonpolicy.py
   - PPO/rlfromscratch/algorithm/baseoffpolicy.py
   - PPO/rlfromscratch/algorithm/basealgorithm.py
   - PPO/rlfromscratch/agent/agent.py
   - PPO/rlfromscratch/memory/memory.py
   - PPO/rlfromscratch/utils/networks.py
   - PPO/rlfromscratch/utils/result.py
   - PPO/rlfromscratch/logger/logger.py
   - PPO/rlfromscratch/config/algorithm/ppo.yaml
   - PPO/rlfromscratch/config/algorithm/sac.yaml
   - PPO/rlfromscratch/scripts/ppo_mujoco.sh
   - PPO/rlfromscratch/scripts/sac_mujoco.sh
3. 不要做无关重构，不要大面积改项目结构。
4. 不要覆盖用户已有成果；如果发现已有改动，先说明并在其基础上继续。
5. 修改代码时优先保持原项目风格，使用已有 agent、buffer、Result、Logger、Hydra 配置体系。
6. 除非明确必要，不新增重依赖。
7. 正式训练优先保留 TensorBoard 日志；如果 SwanLab 连接不稳定，可以设置 use_swanlab=false，但要说明原因。
8. 每完成一个阶段，必须给出：
   - 修改了哪些文件。
   - 跑了哪些命令。
   - 哪些检查通过。
   - 哪些风险或剩余事项仍存在。
9. 如果运行失败，先定位错误来源，不要直接改大范围代码。
10. 报告写作必须贴合实际实现和实际实验结果，不要写成纯理论综述。
```

## 1. 阶段依赖与并行表

| 阶段 | 名称 | 能否并行 | 可并行对象 | 不可并行原因或依赖 |
|---|---|---:|---|---|
| 1 | 任务复核与代码接口盘点 | 可以 | 环境检查、理论初稿 | 正式实现前最好先完成 |
| 2 | 环境检查 | 可以 | 任务复核、理论初稿 | 真实训练依赖它 |
| 3A | PPO 代码实现 | 可以 | 3B、理论初稿 | 只写 `ppo.py` 时可并行 |
| 3B | SAC 代码实现 | 可以 | 3A、理论初稿 | 只写 `sac.py` 时可并行 |
| 4A | PPO 短跑验证 | 部分可以 | 4B | 依赖 3A 完成 |
| 4B | SAC 短跑验证 | 部分可以 | 4A | 依赖 3B 完成 |
| 5A | PPO 基础实验 | 可以 | 5B、不同环境、不同 seed | 依赖 4A 通过 |
| 5B | SAC 基础实验 | 可以 | 5A、不同环境、不同 seed | 依赖 4B 通过 |
| 6A | PPO 消融实验 | 可以 | 6B、不同消融项、不同 seed | 依赖 PPO baseline 选定 |
| 6B | SAC temperature 消融 | 可以 | 6A、不同 alpha、不同 seed | 依赖 4B 通过 |
| 7 | 日志解析与画图脚本 | 可以 | 长训练 | 汇总结果依赖日志产生 |
| 8 | 理论与代码解释写作 | 可以 | 实验运行 | 代码解释要等最终实现稳定 |
| 9 | 实验结果分析 | 部分可以 | PPO/SAC 分开分析 | 依赖图表和表格 |
| 10 | 最终报告整合与编译 | 不建议并行 | 无 | 需要统一全文口径 |

## 2. 阶段 1：任务复核与代码接口盘点

目标：让 Codex 先确认 PDF 任务、TODO、现有接口和实验脚本，输出一个简明但完整的任务盘点。该阶段不改代码。

是否可并行：可与“阶段 2 环境检查”和“阶段 8 理论初稿”并行。

写入范围：不写文件，除非用户明确要求更新计划文档。

```text
请在 C:\coding\py\RL 工作区内复核 PPO/main.pdf 对应的任务要求，并盘点 PPO/rlfromscratch 代码接口。

本阶段不要修改任何代码或文档，只做阅读和总结。

请重点完成：

1. 阅读任务：
   - 先尝试从 PPO/main.pdf 提取文本。
   - 如果 PDF 中文提取乱码，请使用 PPO/main.tex 还原任务结构。
   - 对照 PPO/completion_plan.md，检查任务拆分是否覆盖 main.pdf 的所有章节。

2. 盘点 TODO：
   - 检查 PPO/rlfromscratch/algorithm/ppo.py 中所有 TODO 和 NotImplementedError。
   - 检查 PPO/rlfromscratch/algorithm/sac.py 中所有 TODO 和 NotImplementedError。

3. 盘点接口：
   - 在 agent/agent.py 中确认 ProbabilityA2CAgent 和 SACAgent 的可用方法。
   - 在 memory/memory.py 中确认 ReplayBuffer.sample、ReplayBuffer.add、TrajectoryRollout.masks、pos/full 的含义。
   - 在 utils/networks.py 中确认 actor.get_action、actor.get_log_prob、critic forward、DoubleQFunction 的返回形式。
   - 在 utils/result.py 和 logger/logger.py 中确认训练指标应如何记录。
   - 在 baseonpolicy.py 和 baseoffpolicy.py 中确认 update 调用链。

4. 盘点实验配置：
   - 读取 config/algorithm/ppo.yaml 与 sac.yaml。
   - 读取 scripts/ppo_mujoco.sh 与 sac_mujoco.sh。
   - 总结默认超参数、推荐环境、seed、日志选项。

输出格式：

- 第一部分：main.pdf 要求清单。
- 第二部分：PPO 代码实现需要调用的实际接口。
- 第三部分：SAC 代码实现需要调用的实际接口。
- 第四部分：实验矩阵和日志路径。
- 第五部分：可能导致实现失败的风险点。

验收标准：

- 必须指出 PPO 和 SAC 的具体 TODO 函数。
- 必须说明 TrajectoryRollout 的 mask 只用于去掉 padding transition。
- 必须说明普通 rollout buffer 不需要 padding mask。
- 必须说明 SAC replay buffer sample 会返回 nstep_gamma。
- 必须说明 TensorBoard 是稳定日志保底方案。
```

## 3. 阶段 2：环境检查与最小依赖确认

目标：确认本地能 import 依赖、能创建 MuJoCo 环境、能启动训练入口。该阶段原则上不改算法。

是否可并行：可与“阶段 1 任务复核”和“阶段 8 理论初稿”并行；阻塞所有真实训练。

写入范围：不改代码。若必须新增环境检查脚本，先询问用户。

```text
请在 C:\coding\py\RL\PPO\rlfromscratch 中检查 PPO/SAC 实验运行环境。

本阶段原则上不要修改代码，只运行检查命令并总结结果。

请执行或等价检查：

1. Python 与关键依赖：
   - python --version
   - python -c "import torch; print(torch.__version__)"
   - python -c "import gymnasium; print(gymnasium.__version__)"
   - python -c "import omegaconf, hydra; print('hydra ok')"
   - python -c "from torch.utils.tensorboard import SummaryWriter; print('tensorboard ok')"

2. MuJoCo 环境：
   - python -c "import gymnasium as gym; env=gym.make('Hopper-v5'); print(env.observation_space, env.action_space); env.close()"
   - 如果 Hopper-v5 成功，再检查 Walker2d-v5 和 HalfCheetah-v5。

3. 项目导入：
   - python -c "from algorithm import PPO, SAC; print(PPO, SAC)"
   - python -c "from agent import ProbabilityA2CAgent, SACAgent; print('agents ok')"
   - python -c "from memory import ReplayBuffer, TrajectoryRollout; print('memory ok')"

4. 日志策略：
   - 确认 use_tensorboard=true 能创建 outputs 日志。
   - 如果 swanlab 未安装或网络不稳定，不要强行依赖 SwanLab；记录建议为 use_swanlab=false。

输出格式：

- 列出每条检查命令的结果。
- 如果失败，按优先级给出修复建议。
- 明确说明当前是否可以进入 PPO/SAC smoke test。

验收标准：

- 至少确认 Hopper-v5 可创建。
- 至少确认 PyTorch、Gymnasium、Hydra、TensorBoard 可导入。
- 不修改 ppo.py 或 sac.py。
```

## 4. 阶段 3A：PPO 代码实现

目标：补全 `PPO/rlfromscratch/algorithm/ppo.py`，只实现 PPO，不碰 SAC。

是否可并行：可以和“阶段 3B：SAC 代码实现”并行。

写入范围：

- 允许修改：`PPO/rlfromscratch/algorithm/ppo.py`
- 尽量不修改：其他文件
- 禁止修改：`main.tex`、实验脚本、配置文件，除非发现实现必须改接口并先说明原因

```text
请补全 C:\coding\py\RL\PPO\rlfromscratch\algorithm\ppo.py 中的 PPO TODO。

你只负责 PPO 实现，不要修改 sac.py，不要做无关重构。

开始前请阅读：

- algorithm/ppo.py
- algorithm/baseonpolicy.py
- algorithm/basealgorithm.py
- agent/agent.py 中的 ProbabilityA2CAgent、A2CAgent
- memory/memory.py 中的 ReplayBuffer、TrajectoryRollout
- utils/networks.py 中的 DiagGaussianActor、TanhGaussianActor
- utils/result.py

必须实现：

1. `_update_with_minibatch`
   - 使用 `self.agent.log_prob(states, actions)` 重新计算当前策略下的 log_probs。
   - 使用 `old_log_probs` 计算 ratio。
   - 如果 `self.log_clip_stabilize` 可用于数值稳定，请采用合理方式避免 exp 溢出，并保持 PPO ratio 语义不变。
   - 实现 clipped surrogate objective：
     - `ratio * advantages`
     - `clip(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages`
     - actor loss 是负的 surrogate 均值，因为 optimizer 做最小化。
   - 用 `self.agent.get_value(states)` 得到 value。
   - 实现 critic loss：
     - 默认 MSE(value, returns)。
     - 如果 `self.use_value_clip=true`，加入 PPO value clipping，并取 unclipped 与 clipped loss 的逐元素最大值后均值。
   - 如果 `self.use_entropy_loss=true`，从总 loss 中减去 `self.entropy_coef * entropy`。
   - 总 loss 形式应为：
     - `actor_loss + self.value_coef * critic_loss - entropy_bonus`
   - 执行 optimizer zero_grad、backward、可选 `torch.nn.utils.clip_grad_norm_`、step。
   - 返回一个 dict，包含至少：
     - `actor_loss`
     - `critic_loss`
     - `entropy`
     - `loss`
     - `ratio_mean`
     - `clip_fraction`
     - `approx_kl`
     - `value_mean`

2. `_update_policy`
   - 创建 `Result("train")`。
   - 支持 `collect_traj=true` 和 `collect_traj=false` 两条路径。
   - `collect_traj=true`：
     - 用 `compute_advantages_from_traj()` 得到 returns、advantages、old_values。
     - 从 `self.traj_rollout` 读取 states、actions、log_probs、masks。
     - 使用 masks 去掉 padding 的 transition。
   - `collect_traj=false`：
     - 用 `compute_advantages_from_rollout()` 得到 returns、advantages、old_values。
     - 从 `self.buffer.buffer` 读取 states、actions、log_probs。
     - 普通 rollout 是固定长度采样，不需要 padding mask。
     - 注意 replay buffer 满时，不能只按 `pos` 判断有效长度；如果涉及有效长度判断，应使用 `buffer_size if full else pos`。
   - 展平环境维度和时间维度，使 batch 形状适配网络。
   - 把 numpy 转为 torch tensor 并放到 `self.device`。
   - 如果 `self.advan_norm=true`，执行 advantage normalization：
     - `(advantages - advantages.mean()) / (advantages.std() + self._eps)`
     - 说明它改变梯度尺度但不改变优势相对正负排序。
   - 对样本 shuffle，按 `self.minibatch_size` 分批。
   - 每个 minibatch 调用 `_update_with_minibatch`。
   - 把 minibatch 返回指标聚合进 Result。若 Result 不允许重复 key，请先累积 list，最后写均值。
   - 如果 `self.lr_decay=true`，按现有 scheduler 机制 step。
   - 正确递增 `self.gradient_step`。

实现约束：

- 不要引入新的算法结构。
- 不要修改 ProbabilityA2CAgent 的公共接口，除非绝对必要。
- 不要把 numpy 和 torch 混在 loss 计算里。
- old_log_probs、advantages、returns、old_values 最终都应是一维 batch tensor。
- value tensor 如果是 `(batch, 1)`，要 squeeze 到 `(batch,)` 再计算。

验证：

1. 静态检查：
   - rg -n "TODO|NotImplementedError" algorithm/ppo.py
2. 最短 smoke test：
   - python run_ppo.py algorithm=ppo env=mujoco env.name=Hopper-v5 total_epoch=3 interact_per_epoch=16 algorithm.update_epochs=1 algorithm.minibatch_size=16 use_swanlab=false use_tensorboard=true train_log_interval=1 test_interval=2 seed=0

完成后请汇报：

- 修改了哪些行或函数。
- PPO clipped surrogate、value clipping、entropy loss 的实际代码形式。
- collect_traj=true 与 false 的数据处理差异。
- smoke test 是否通过；如果未通过，给出错误和下一步修复方案。
```

## 5. 阶段 3B：SAC 代码实现

目标：补全 `PPO/rlfromscratch/algorithm/sac.py`，只实现 SAC，不碰 PPO。

是否可并行：可以和“阶段 3A：PPO 代码实现”并行。

写入范围：

- 允许修改：`PPO/rlfromscratch/algorithm/sac.py`
- 尽量不修改：其他文件
- 禁止修改：`main.tex`、实验脚本、配置文件，除非发现实现必须改接口并先说明原因

```text
请补全 C:\coding\py\RL\PPO\rlfromscratch\algorithm\sac.py 中的 SAC TODO。

你只负责 SAC 实现，不要修改 ppo.py，不要做无关重构。

开始前请阅读：

- algorithm/sac.py
- algorithm/baseoffpolicy.py
- algorithm/basealgorithm.py
- agent/agent.py 中的 SACAgent
- memory/memory.py 中的 ReplayBuffer.sample
- utils/networks.py 中的 TanhGaussianActor、QFunction、DoubleQFunction
- utils/result.py
- algorithm/td3.py，可作为 target network update 和 critic 优化风格参考，但不要照搬 TD3 逻辑

必须实现 `_update_policy`：

1. 训练模式与 Result
   - 调用 actor/critic 的 train mode。
   - 创建 `Result("train")`。

2. Replay buffer 采样
   - 调用 `self.buffer.sample(self.batch_size)`。
   - 读取 states、actions、rewards、dones、next_states、nstep_gamma。
   - 转为 torch tensor，并放到 `self.device`。
   - rewards、dones、nstep_gamma 形状应适配 `(batch, 1)` 的 Q 值。

3. Temperature
   - 使用 `alpha = self.log_temp.exp()`。
   - fixed temperature 情况下 `learn_temp=false`，仍然应使用 `init_temp` 对应的 `log_temp.exp()`。
   - actor 和 critic target 中使用 detach 后的 alpha，避免 critic 更新反向传播到 temperature。

4. Soft Bellman target
   - 在 `torch.no_grad()` 内计算 target。
   - 从当前策略对 next_states 重采样 next_actions 和 next_log_probs。
   - 如果 `self.agent.use_target=true`，用 target critic；否则用当前 critic。
   - double critic 时取 min Q。
   - target 形式：
     - `target_q = rewards + nstep_gamma * (1 - dones) * (next_q - alpha * next_log_probs)`
   - 注意 next_log_probs 需要 unsqueeze 成 `(batch, 1)`。

5. Critic 更新
   - 当前 critic 计算 q1/q2 或 q。
   - double critic：
     - `critic_loss = mse(q1, target_q) + mse(q2, target_q)`
     - td_error 可记录两个 critic 的平均绝对误差。
   - single critic：
     - `critic_loss = mse(q, target_q)`
   - critic optimizer 单独 zero_grad/backward/step。

6. Actor 更新
   - 用 `self.agent.resample_action(states)` 或 actor.get_action 对当前 states 重新采样动作。
   - 用当前 critic 评估新动作。
   - double critic 取 min Q。
   - actor loss：
     - `mean(alpha.detach() * log_probs.unsqueeze(1) - q_pi)`
   - actor optimizer 单独 zero_grad/backward/step。

7. Temperature 更新
   - 如果 `self.learn_temp=true`：
     - 使用 `target_entropy`，目标可采用 `-(self.log_temp * (log_probs + self.target_entropy).detach()).mean()` 或等价形式。
     - 根据 `self.update_log_temp` 的语义保持实现一致；如果代码中没有现成分支，先解释选择。
     - temp optimizer 单独 zero_grad/backward/step。
   - 如果 `learn_temp=false`：
     - 不更新 temperature。
     - 仍记录 alpha。

8. Target network 更新
   - 如果 `self.use_target=true` 且 `self.gradient_step % self.target_update_interval == 0`，调用 `self.agent.update_target()`。
   - 注意更新时机要和已有项目风格一致。

9. 指标记录
   - Result 至少记录：
     - `critic_loss`
     - `actor_loss`
     - `entropy`
     - `alpha`
     - `q_mean`
     - `target_q_mean`
     - `td_error`
     - `temp_loss`，如果 learn_temp=false 可记录 0 或不记录，但要保持日志稳定
   - 递增 `self.gradient_step`。
   - 返回 Result。

实现约束：

- target_q 必须 detach，避免 critic target 反传。
- actor loss 必须使用当前策略重新采样动作，不能直接使用 replay buffer 中的旧 actions。
- double critic target 必须取 min，避免 Q 过估计。
- 不要修改 ReplayBuffer.sample 的语义。
- 不要新增依赖。

验证：

1. 静态检查：
   - rg -n "TODO|NotImplementedError" algorithm/sac.py
2. 最短 smoke test：
   - python run_sac.py algorithm=sac env=mujoco env.name=Hopper-v5 total_epoch=200 start_train_step=20 interact_per_epoch=1 update_step_per_epoch=1 use_swanlab=false use_tensorboard=true train_log_interval=20 test_interval=100 seed=0

完成后请汇报：

- 修改了哪些行或函数。
- soft Bellman target、double critic、actor loss、temperature update 的实际代码形式。
- smoke test 是否通过；如果未通过，给出错误和下一步修复方案。
```

## 6. 阶段 4A：PPO 短跑验证与修复

目标：用很小的训练配置验证 PPO 实现，不开始正式长跑。

是否可并行：可以和 SAC 短跑并行，但同一 GPU 上建议串行。

写入范围：

- 允许修改：`algorithm/ppo.py`
- 如需新增极小测试脚本，可写到 `PPO/rlfromscratch/scripts/`，但优先直接用命令验证。

```text
请验证 PPO 实现是否能在最小配置下跑通，并修复本阶段暴露出来的 PPO 问题。

工作目录：

C:\coding\py\RL\PPO\rlfromscratch

请先运行：

python run_ppo.py algorithm=ppo env=mujoco env.name=Hopper-v5 total_epoch=3 interact_per_epoch=16 algorithm.update_epochs=1 algorithm.minibatch_size=16 use_swanlab=false use_tensorboard=true train_log_interval=1 test_interval=2 seed=0

如果失败：

1. 只定位 PPO 相关错误。
2. 优先检查：
   - states/actions/log_probs/returns/advantages 的 shape。
   - value 是否从 `(batch,1)` squeeze 到 `(batch,)`。
   - old_log_probs 与 new_log_probs 是否同形。
   - Result 是否重复写同名 key。
   - collect_traj=false 是否没有错误使用 masks。
   - buffer 满时是否正确处理有效长度。
3. 修复范围优先限定在 `algorithm/ppo.py`。

如果通过，再运行一个略长一点的检查：

python run_ppo.py algorithm=ppo env=mujoco env.name=Hopper-v5 total_epoch=10 interact_per_epoch=32 algorithm.update_epochs=2 algorithm.minibatch_size=32 use_swanlab=false use_tensorboard=true train_log_interval=1 test_interval=5 seed=0

验收标准：

- 两条命令至少第一条通过。
- 没有 NaN loss。
- 控制台或日志中能看到 train 指标。
- outputs 中生成 TensorBoard event file。

完成后请汇报：

- 命令是否通过。
- 关键日志指标是否出现。
- 如果改了代码，说明具体修复点。
- 是否可以进入 PPO 基础实验。
```

## 7. 阶段 4B：SAC 短跑验证与修复

目标：用小步数验证 SAC 实现，不开始正式长跑。

是否可并行：可以和 PPO 短跑并行，但同一 GPU 上建议串行。

写入范围：

- 允许修改：`algorithm/sac.py`
- 如需新增极小测试脚本，可写到 `PPO/rlfromscratch/scripts/`，但优先直接用命令验证。

```text
请验证 SAC 实现是否能在最小配置下跑通，并修复本阶段暴露出来的 SAC 问题。

工作目录：

C:\coding\py\RL\PPO\rlfromscratch

请先运行：

python run_sac.py algorithm=sac env=mujoco env.name=Hopper-v5 total_epoch=200 start_train_step=20 interact_per_epoch=1 update_step_per_epoch=1 use_swanlab=false use_tensorboard=true train_log_interval=20 test_interval=100 seed=0

如果失败：

1. 只定位 SAC 相关错误。
2. 优先检查：
   - ReplayBuffer.sample 返回字段是否包含 nstep_gamma。
   - rewards/dones/nstep_gamma 是否 reshape 到 `(batch,1)`。
   - target_q 是否 detach。
   - next_log_probs 是否 unsqueeze。
   - double critic 返回是否为 `(q1, q2)`。
   - actor loss 是否没有把 replay buffer 旧动作拿来更新策略。
   - target network 是否初始化并按 interval 更新。
3. 修复范围优先限定在 `algorithm/sac.py`。

如果通过，再运行：

python run_sac.py algorithm=sac env=mujoco env.name=Hopper-v5 total_epoch=1000 start_train_step=100 interact_per_epoch=1 update_step_per_epoch=1 use_swanlab=false use_tensorboard=true train_log_interval=100 test_interval=500 seed=0

验收标准：

- 第一条命令通过。
- 没有 NaN critic loss 或 actor loss。
- outputs 中生成 TensorBoard event file。
- 日志中至少有 actor_loss、critic_loss、entropy、alpha、q_mean 或 td_error。

完成后请汇报：

- 命令是否通过。
- 关键日志指标是否出现。
- 如果改了代码，说明具体修复点。
- 是否可以进入 SAC 基础实验。
```

## 8. 阶段 5A：PPO 基础实验调度

目标：跑 PPO 在至少三个 MuJoCo 环境上的基础实验，产生日志供报告使用。

是否可并行：可以按环境和 seed 并行；也可以和 SAC 基础实验并行。受 GPU/CPU 资源限制。

写入范围：

- 优先不改代码。
- 可新增脚本：`PPO/rlfromscratch/scripts/ppo_baseline_win.ps1` 或 `ppo_baseline.sh`
- 不要覆盖已有 `ppo_mujoco.sh`，除非用户明确要求。

```text
请为 PPO 基础实验创建或执行清晰的实验调度方案。

前置条件：

- PPO smoke test 已通过。
- 工作目录是 C:\coding\py\RL\PPO\rlfromscratch。

目标环境：

- Hopper-v5
- Walker2d-v5
- HalfCheetah-v5

目标 seed：

- 正式目标为 seed=0/1/2。
- 如果算力不足，先跑每个环境 seed=0。

建议配置：

1. Hopper-v5
   - total_epoch=1500
   - interact_per_epoch=256
   - algorithm.update_epochs=5
   - algorithm.minibatch_size=256
   - env.obs_norm=true
   - algorithm.return_scaling=true
   - algorithm.lr_decay=true
   - algorithm.rescale=false

2. Walker2d-v5
   - total_epoch=1500
   - interact_per_epoch=256
   - algorithm.update_epochs=5
   - algorithm.minibatch_size=256
   - env.obs_norm=true
   - algorithm.return_scaling=true
   - algorithm.lr_decay=true
   - algorithm.rescale=false

3. HalfCheetah-v5
   - total_epoch=3000
   - interact_per_epoch=128
   - algorithm.update_epochs=5
   - algorithm.minibatch_size=256
   - env.obs_norm=true
   - algorithm.return_scaling=false
   - algorithm.rescale=true
   - algorithm.initialize=true

通用设置：

- algorithm=ppo
- env=mujoco
- algorithm.collect_traj=false
- algorithm.buffer_name=ReplayBuffer
- algorithm.use_grad_clip=true
- train_action_deterministic=false
- use_tensorboard=true
- use_swanlab=false，除非确认 SwanLab 稳定可用
- train_log_interval=10
- test_interval=5
- save_interval=1000
- experiment_name 要包含算法、环境、seed、baseline，例如 `PPO-baseline-Hopper-v5-seed-0`

请完成：

1. 给出可复制的 PowerShell 命令或新增 Windows 脚本。
2. 如果新增脚本，脚本必须按环境和 seed 循环，并清晰设置 experiment_name。
3. 不要立即启动特别长的全部实验，除非用户明确同意；可以先启动 seed=0 或给出启动命令。
4. 说明哪些命令可以并行运行，哪些建议串行。

完成后请汇报：

- 实验矩阵。
- 每条命令或脚本路径。
- 预计输出日志目录格式。
- 是否已经启动训练；如果启动了，给出进程和日志位置。
```

## 9. 阶段 5B：SAC 基础实验调度

目标：跑 SAC 在至少三个 MuJoCo 环境上的基础实验，产生日志供报告使用。

是否可并行：可以按环境和 seed 并行；也可以和 PPO 基础实验并行。SAC 训练通常更久，应谨慎占用资源。

写入范围：

- 优先不改代码。
- 可新增脚本：`PPO/rlfromscratch/scripts/sac_baseline_win.ps1` 或 `sac_baseline.sh`
- 不要覆盖已有 `sac_mujoco.sh`，除非用户明确要求。

```text
请为 SAC 基础实验创建或执行清晰的实验调度方案。

前置条件：

- SAC smoke test 已通过。
- 工作目录是 C:\coding\py\RL\PPO\rlfromscratch。

目标环境：

- Hopper-v5
- Walker2d-v5
- HalfCheetah-v5

目标 seed：

- 正式目标为 seed=0/1/2。
- 如果算力不足，先跑每个环境 seed=0。

建议配置：

- algorithm=sac
- env=mujoco
- env.num_training_envs=1
- train_action_deterministic=false
- use_tensorboard=true
- use_swanlab=false，除非确认 SwanLab 稳定可用
- total_epoch=1500000
- interact_per_epoch=1
- algorithm.buffer_size=1000000
- algorithm.batch_size=256
- algorithm.learn_temp=false
- algorithm.init_temp=0.2
- algorithm.actor_lr=3e-4
- algorithm.critic_lr=3e-4
- algorithm.target_update_tau=0.005
- save_interval=100000
- test_interval=10000
- train_log_interval=10000
- experiment_name 要包含算法、环境、seed、baseline，例如 `SAC-baseline-Hopper-v5-seed-0`

如果 Humanoid-v5 被纳入扩展：

- 可使用 init_temp=0.05 作为起点。
- 训练成本高，除非用户明确需要，不作为最低交付核心。

请完成：

1. 给出可复制的 PowerShell 命令或新增 Windows 脚本。
2. 如果新增脚本，脚本必须按环境和 seed 循环，并清晰设置 experiment_name。
3. 不要立即启动特别长的全部实验，除非用户明确同意；可以先启动 seed=0 或给出启动命令。
4. 说明哪些命令可以并行运行，哪些建议串行。

完成后请汇报：

- 实验矩阵。
- 每条命令或脚本路径。
- 预计输出日志目录格式。
- 是否已经启动训练；如果启动了，给出进程和日志位置。
```

## 10. 阶段 6A：PPO Implementation Details 消融

目标：完成 PDF 要求的至少 3 个 PPO implementation details 消融实验。

是否可并行：可以按消融项、环境、seed 并行；必须保证每个 A/B 对照只改一个变量。

写入范围：

- 优先不改算法代码。
- 可新增脚本：`PPO/rlfromscratch/scripts/ppo_ablation_win.ps1`
- 可新增实验说明：`PPO/rlfromscratch/experiments/ppo_ablation_matrix.md`

```text
请设计并调度 PPO implementation details 消融实验。

前置条件：

- PPO smoke test 已通过。
- PPO baseline 配置已确定。
- 工作目录是 C:\coding\py\RL\PPO\rlfromscratch。

最低要求：

- 至少选择 3 个 implementation details。
- 推荐选择：
  - obs_norm
  - return_scaling
  - advan_norm
- 每个消融都必须有 baseline 与 ablation。
- 每次只改变一个变量，其余参数保持一致。

建议代表环境：

- 优先 Hopper-v5，因为训练较快且终止条件敏感。
- 如果时间允许，再把差异最明显的设置扩展到 HalfCheetah-v5 或 Walker2d-v5。

推荐 A/B 配置：

1. obs_norm
   - A: env.obs_norm=true
   - B: env.obs_norm=false

2. return_scaling
   - A: algorithm.return_scaling=true
   - B: algorithm.return_scaling=false

3. advan_norm
   - A: algorithm.advan_norm=true
   - B: algorithm.advan_norm=false

基础固定参数建议：

- algorithm=ppo
- env=mujoco
- env.name=Hopper-v5
- total_epoch=1500
- interact_per_epoch=256
- algorithm.update_epochs=5
- algorithm.minibatch_size=256
- algorithm.collect_traj=false
- algorithm.buffer_name=ReplayBuffer
- algorithm.use_grad_clip=true
- algorithm.lr_decay=true
- train_action_deterministic=false
- use_tensorboard=true
- use_swanlab=false
- train_log_interval=10
- test_interval=5
- save_interval=1000

seed 策略：

- 最低：每组 seed=0。
- 较好：每组 seed=0/1/2。
- 报告中必须说明 seed 数。

请完成：

1. 输出完整实验矩阵表。
2. 给出可复制命令，或新增脚本。
3. 每个 experiment_name 必须包含：
   - PPO
   - ablation
   - 环境名
   - 变量名
   - 变量取值
   - seed
4. 明确哪些命令可以并行运行。
5. 如果已有 baseline 结果可复用，不要重复跑 baseline；请说明复用依据。

完成后请汇报：

- 消融矩阵。
- 命令或脚本路径。
- 哪些实验已启动，哪些还没启动。
- 每个消融项预期要在报告中分析哪些指标。
```

## 11. 阶段 6B：SAC Fixed Temperature 消融

目标：完成 PDF 要求的 SAC 固定 temperature 对比实验。

是否可并行：可以按 alpha、环境、seed 并行；资源不足时先固定一个环境。

写入范围：

- 优先不改算法代码。
- 可新增脚本：`PPO/rlfromscratch/scripts/sac_temperature_win.ps1`
- 可新增实验说明：`PPO/rlfromscratch/experiments/sac_temperature_matrix.md`

```text
请设计并调度 SAC fixed temperature 消融实验。

前置条件：

- SAC smoke test 已通过。
- 工作目录是 C:\coding\py\RL\PPO\rlfromscratch。

实验变量：

- 固定 algorithm.learn_temp=false。
- 修改 algorithm.init_temp。
- alpha/init_temp 取值：
  - 0.05
  - 0.1
  - 0.2
  - 0.5
  - 1.0

最低实验方案：

- 环境：Hopper-v5。
- seed：0。
- 5 个 alpha 都跑。

较好实验方案：

- 环境：Hopper-v5、Walker2d-v5、HalfCheetah-v5。
- seed：0。
- 每个环境 5 个 alpha。

完整实验方案：

- 环境：Hopper-v5、Walker2d-v5、HalfCheetah-v5。
- seed：0/1/2。
- 总计 3 * 5 * 3 = 45 个 run。

基础固定参数建议：

- algorithm=sac
- env=mujoco
- env.num_training_envs=1
- train_action_deterministic=false
- total_epoch=1500000
- interact_per_epoch=1
- algorithm.buffer_size=1000000
- algorithm.batch_size=256
- algorithm.actor_lr=3e-4
- algorithm.critic_lr=3e-4
- algorithm.target_update_tau=0.005
- use_tensorboard=true
- use_swanlab=false
- save_interval=100000
- test_interval=10000
- train_log_interval=10000

请完成：

1. 输出完整实验矩阵表。
2. 给出可复制命令，或新增脚本。
3. 每个 experiment_name 必须包含：
   - SAC
   - temp
   - 环境名
   - alpha 值
   - seed
4. 明确哪些命令可以并行运行。
5. 说明资源不足时的降级方案。

报告分析预期：

- 比较不同 alpha 下 reward 曲线的收敛速度和最终性能。
- 比较 entropy 是否过高或过低。
- 比较 critic loss、actor loss、Q value 是否出现异常。
- 解释小 alpha 探索弱、大 alpha 探索强但可能牺牲回报的现象。
- 讨论固定 temperature 与自动调节 temperature 的优缺点。

完成后请汇报：

- 消融矩阵。
- 命令或脚本路径。
- 哪些实验已启动，哪些还没启动。
- 每个 alpha 预期在报告中如何比较。
```

## 12. 阶段 7：日志解析、汇总和画图

目标：把 TensorBoard 或 SwanLab 日志整理成报告图表和统计表。

是否可并行：脚本开发可与训练并行；最终汇总依赖训练完成。

写入范围：

- 允许新增：
  - `PPO/rlfromscratch/scripts/analyze_logs.py`
  - `PPO/rlfromscratch/figures/`
  - `PPO/rlfromscratch/tables/`
  - `PPO/rlfromscratch/analysis/`
- 不要修改算法训练逻辑。

```text
请为 PPO/SAC 实验日志编写或执行汇总画图流程。

工作目录：

C:\coding\py\RL\PPO\rlfromscratch

输入：

- outputs/ 下的 TensorBoard event files。
- 如果存在 SwanLab 导出结果，也可以读取，但 TensorBoard 是优先稳定来源。

请先检查：

1. outputs 目录结构。
2. 每个 run 的 experiment_name。
3. event file 是否包含以下指标。

PPO 关注指标：

- reward_mean 或 test reward
- actor_loss
- critic_loss
- entropy
- loss
- ratio_mean
- clip_fraction
- approx_kl
- value_mean

SAC 关注指标：

- reward_mean 或 test reward
- critic_loss
- actor_loss
- entropy
- alpha
- q_mean
- target_q_mean
- td_error

请完成：

1. 如果还没有现成脚本，请新增一个日志解析脚本。
2. 脚本应支持：
   - 扫描 outputs。
   - 读取 TensorBoard scalar。
   - 按算法、环境、seed、实验变量分组。
   - 输出 CSV 汇总。
   - 画 reward 曲线。
   - 对多 seed 曲线画均值，最好加 std 或 shaded band。
3. 输出建议路径：
   - figures/ppo_baseline_rewards.png
   - figures/ppo_ablation_rewards.png
   - figures/sac_baseline_rewards.png
   - figures/sac_temperature_rewards.png
   - tables/ppo_baseline_summary.csv
   - tables/ppo_ablation_summary.csv
   - tables/sac_baseline_summary.csv
   - tables/sac_temperature_summary.csv
4. 如果日志不完整：
   - 明确列出缺哪些 run。
   - 明确列出缺哪些指标。
   - 不要编造结果。

验收标准：

- 至少能生成基础 reward 曲线。
- 至少能生成一份 summary CSV。
- 图名、轴名、legend 清楚。
- 可区分算法、环境、seed 和 ablation/temp 设置。

完成后请汇报：

- 新增或修改的脚本。
- 读取了哪些日志目录。
- 生成了哪些图和表。
- 哪些实验结果缺失，是否影响报告。
```

## 13. 阶段 8A：PPO 理论与代码解释写作

目标：为报告撰写 PPO 部分，不写实验结论。

是否可并行：可以和训练、SAC 理论写作并行；代码解释应等 PPO 实现稳定后写。

写入范围：

- 如果最终报告使用 TeX：允许修改 `PPO/main.tex` 的 PPO 相关小节。
- 如果用户要求先写草稿：新增 `PPO/report_draft_ppo.md`。
- 不要修改 SAC 部分。

```text
请根据当前 PPO 实现，为实验报告撰写 PPO 理论与代码解释部分。

前置条件：

- PPO/rlfromscratch/algorithm/ppo.py 已经实现并通过 smoke test。

请阅读：

- PPO/main.pdf 或 PPO/main.tex 的 PPO 章节要求。
- PPO/rlfromscratch/algorithm/ppo.py。
- PPO/rlfromscratch/algorithm/baseonpolicy.py。
- PPO/rlfromscratch/agent/agent.py。
- PPO/rlfromscratch/memory/memory.py。

需要写作的内容：

1. PPO clipped surrogate objective 的实现公式：
   - 写出 `ratio = exp(new_log_prob - old_log_prob)`。
   - 写出 unclipped 和 clipped surrogate。
   - 说明 actor loss 为什么取负号。
   - 解释 clip 如何限制策略更新幅度。

2. 分别解释 advantage 正负时 clip 的作用：
   - 当 advantage > 0，限制提升好动作概率过猛。
   - 当 advantage < 0，限制降低坏动作概率过猛。

3. entropy loss：
   - 说明 entropy 在 PPO 中鼓励探索。
   - 解释 entropy_coef 过大和过小时的影响。
   - 结合当前实现说明 entropy loss 在 total loss 中的符号。

4. mask 与 padding：
   - 解释 collect_traj=true 时 TrajectoryRollout 为了存储不同长度轨迹而 padding。
   - 说明 masks 用于移除 padding transition。
   - 说明 collect_traj=false 的 ReplayBuffer 是固定步数 rollout，不需要 padding mask。

5. advantage normalization：
   - 指出实现位置。
   - 说明它不会改变每个样本优势的相对排序和正负结构，但会改变梯度尺度。
   - 解释为什么通常提升训练稳定性。

6. PPO total loss：
   - 写清 actor loss、critic loss、entropy loss 的符号和权重。
   - 说明 `value_coef`、`entropy_coef`、`eps_clip` 的作用。

7. PPO 与 TRPO 的联系：
   - TRPO 用 KL trust region 约束更新。
   - PPO 用 clipped surrogate 近似控制新旧策略差异。
   - 二者都关注不要让策略单次更新过大。

写作要求：

- 中文撰写。
- 语气像课程实验报告，不要像大模型泛泛总结。
- 必须结合当前代码变量名和函数名。
- 不要编造实验结果。
- 如果写入 main.tex，保持 TeX 可编译格式。

完成后请汇报：

- 写入了哪个文件。
- 覆盖了 PDF 中哪些 PPO 问题。
- 哪些内容还需要等实验结果补充。
```

## 14. 阶段 8B：SAC 理论与代码解释写作

目标：为报告撰写 SAC 部分，不写实验结论。

是否可并行：可以和训练、PPO 理论写作并行；代码解释应等 SAC 实现稳定后写。

写入范围：

- 如果最终报告使用 TeX：允许修改 `PPO/main.tex` 的 SAC 相关小节。
- 如果用户要求先写草稿：新增 `PPO/report_draft_sac.md`。
- 不要修改 PPO 部分。

```text
请根据当前 SAC 实现，为实验报告撰写 SAC 理论与代码解释部分。

前置条件：

- PPO/rlfromscratch/algorithm/sac.py 已经实现并通过 smoke test。

请阅读：

- PPO/main.pdf 或 PPO/main.tex 的 SAC 章节要求。
- PPO/rlfromscratch/algorithm/sac.py。
- PPO/rlfromscratch/algorithm/baseoffpolicy.py。
- PPO/rlfromscratch/agent/agent.py 中的 SACAgent。
- PPO/rlfromscratch/memory/memory.py。
- PPO/rlfromscratch/utils/networks.py。

需要写作的内容：

1. SAC 一次参数更新流程：
   - replay buffer 采样。
   - soft Bellman target。
   - double Q critic 更新。
   - actor 更新。
   - temperature 更新。
   - target network 更新。

2. soft Bellman backup：
   - 写出 target Q 公式。
   - 说明 entropy 项 `- alpha log pi(a|s)` 的作用。
   - 说明 target 计算中为什么要 detach 或放在 no_grad 中。

3. double critic：
   - 说明两个 Q 网络如何缓解过估计。
   - 说明 target 中为什么取 `min(q1, q2)`。

4. actor 更新：
   - 说明 actor loss 是 `E[alpha log pi(a|s) - Q(s,a)]`。
   - 说明为什么要从当前策略重新采样动作，而不是直接使用 replay buffer 中旧动作。
   - 结合 reparameterization 说明梯度如何传到 actor。

5. temperature：
   - 如果 `learn_temp=false`，说明本实验固定 alpha。
   - 如果 `learn_temp=true`，说明 temperature 的优化目标是让策略 entropy 接近 target entropy。
   - 解释 alpha 过大和过小的影响。

6. SAC 策略优化目标证明：
   - 从最大熵强化学习目标出发。
   - 说明策略改进等价于最小化 `alpha log pi - Q`。
   - 把公式对应到当前代码中的 actor loss。

写作要求：

- 中文撰写。
- 语气像课程实验报告。
- 必须结合当前代码变量名和函数名。
- 不要编造实验结果。
- 如果写入 main.tex，保持 TeX 可编译格式。

完成后请汇报：

- 写入了哪个文件。
- 覆盖了 PDF 中哪些 SAC 问题。
- 哪些内容还需要等实验结果补充。
```

## 15. 阶段 9A：PPO 实验结果分析写作

目标：根据 PPO 基础实验和消融实验结果写报告分析。

是否可并行：可以和 SAC 结果分析并行；依赖 PPO 图表和表格。

写入范围：

- 如果最终报告使用 TeX：允许修改 `PPO/main.tex` 的 PPO 实验结果小节。
- 如果先写草稿：新增或更新 `PPO/report_draft_ppo.md`。
- 不要修改 SAC 实验分析。

```text
请根据已有 PPO 实验日志、图表和表格，撰写 PPO 实验结果分析。

前置条件：

- PPO 基础实验至少有 3 个环境结果，或明确知道哪些结果缺失。
- PPO implementation details 消融至少有 3 个变量的对比结果。
- 已生成或可读取 reward 曲线与 summary CSV。

请先检查：

- figures/ppo_baseline_rewards.png
- figures/ppo_ablation_rewards.png
- tables/ppo_baseline_summary.csv
- tables/ppo_ablation_summary.csv
- outputs/ 中相关 run

需要分析：

1. 三个环境训练难度是否一致：
   - 对比 reward 曲线。
   - 结合状态维度、动作维度、终止条件、reward scale 解释。
   - 说明哪个环境更稳定、哪个方差更大、哪个收敛更慢。

2. implementation details 的影响：
   - obs_norm：状态归一化是否明显提升稳定性。
   - return_scaling：是否改善 critic loss 或 reward 曲线。
   - advan_norm：是否降低策略梯度尺度波动。
   - 如果某项影响不明显，也要如实说明。

3. 高方差、性能回退或训练崩溃：
   - 查看 ratio、advantage、entropy、value loss、clip_fraction、approx_kl。
   - 用这些指标解释现象，不要只看 reward。

4. 填表：
   - 每个环境的基础超参数。
   - 每个消融项的 A/B 设置和主要观察结论。

写作要求：

- 不要编造数值。
- 如果只有单 seed，要明确写“本实验仅基于 seed=0，方差结论有限”。
- 如果有 3 seed，报告均值和方差。
- 图表引用名称必须和实际文件名一致。
- 结论要和曲线一致，不能为了好看反着写。

完成后请汇报：

- 写入了哪个文件。
- 引用了哪些图表和 CSV。
- 哪些结果完整，哪些仍缺失。
- 是否满足 main.pdf 中 PPO 结果分析要求。
```

## 16. 阶段 9B：SAC 实验结果分析写作

目标：根据 SAC 基础实验和 temperature 消融结果写报告分析。

是否可并行：可以和 PPO 结果分析并行；依赖 SAC 图表和表格。

写入范围：

- 如果最终报告使用 TeX：允许修改 `PPO/main.tex` 的 SAC 实验结果小节。
- 如果先写草稿：新增或更新 `PPO/report_draft_sac.md`。
- 不要修改 PPO 实验分析。

```text
请根据已有 SAC 实验日志、图表和表格，撰写 SAC 实验结果分析。

前置条件：

- SAC 基础实验至少有 3 个环境结果，或明确知道哪些结果缺失。
- SAC fixed temperature 消融至少有一个环境的五个 alpha 对比结果。
- 已生成或可读取 reward 曲线与 summary CSV。

请先检查：

- figures/sac_baseline_rewards.png
- figures/sac_temperature_rewards.png
- tables/sac_baseline_summary.csv
- tables/sac_temperature_summary.csv
- outputs/ 中相关 run

需要分析：

1. SAC 训练过程指标：
   - critic loss 是否稳定。
   - actor loss 是否异常。
   - entropy 是否塌缩或过高。
   - Q value 是否发散。
   - TD error 是否持续过大。

2. fixed temperature 影响：
   - alpha=0.05、0.1、0.2、0.5、1.0 的 reward 曲线差异。
   - 小 alpha 的利用倾向与探索不足风险。
   - 大 alpha 的探索增强与短期 reward 下降风险。
   - 哪个 alpha 在当前环境上效果最好。

3. 不同环境敏感度：
   - 如果多个环境都有结果，比较不同环境对 alpha 的敏感程度。
   - 结合动作维度、reward scale、局部最优、训练稳定性解释。

4. fixed temperature 与自动调节 temperature：
   - fixed temperature 简单、可控、便于消融。
   - 自动 temperature 更自适应，但多一个优化过程，可能引入额外不稳定。

5. 填表：
   - SAC 基础实验超参数表。
   - SAC temperature 消融表。

写作要求：

- 不要编造数值。
- 如果只有单 seed，要明确说明统计限制。
- 图表引用名称必须和实际文件名一致。
- 分析必须结合 critic loss、actor loss、entropy、Q value 等指标，不只看 reward。

完成后请汇报：

- 写入了哪个文件。
- 引用了哪些图表和 CSV。
- 哪些结果完整，哪些仍缺失。
- 是否满足 main.pdf 中 SAC 结果分析要求。
```

## 17. 阶段 9C：PPO 与 SAC 对比、总结反思

目标：完成报告最后的算法对比和总结反思。

是否可并行：不建议太早并行；理论对比可以提前，实验对比必须等 PPO/SAC 基础结果都有。

写入范围：

- 允许修改 `PPO/main.tex` 的“PPO 与 SAC 对比分析”和“总结与反思”章节。
- 不要再改算法代码。

```text
请根据当前 PPO 和 SAC 的实现与实验结果，撰写报告中的“PPO 与 SAC 对比分析”和“总结与反思”。

前置条件：

- PPO 与 SAC 至少都有基础实验结果。
- 已有对应 reward 曲线和 summary 表。
- PPO/SAC 理论与代码解释部分已经写好或有草稿。

需要写作：

1. on-policy 与 off-policy 对比：
   - PPO 是 on-policy，样本只能在当前或近似当前策略下使用。
   - SAC 是 off-policy，可以复用 replay buffer 数据。
   - 分析样本效率、训练稳定性、实现复杂度和超参数敏感度。

2. 探索机制对比：
   - PPO 使用 entropy bonus 作为辅助正则项。
   - SAC 把 entropy 放进最大熵目标，是优化目标的一部分。
   - 解释二者对随机性和探索的不同控制方式。

3. 实验结果对比：
   - 按环境比较 reward 曲线。
   - 比较收敛速度、最终回报、曲线方差。
   - 如果实验不完整，明确说明限制。

4. 实现体会：
   - PPO clipped surrogate objective 给策略更新加了保守约束。
   - SAC soft Bellman backup 和 double critic 共同影响稳定性。
   - temperature 对探索强度的影响很直接。

5. 总结反思：
   - 说明本次实现中最容易出错的点。
   - 说明实验中最明显的现象。
   - 说明如果继续改进，会优先补哪些实验或指标。

写作要求：

- 中文撰写。
- 不要编造结果。
- 对比结论必须和已有曲线一致。
- 如果只有 seed=0，避免过强统计结论。
- 语言要像实验报告，不要像科普文章。

完成后请汇报：

- 写入了哪个文件。
- 引用了哪些 PPO/SAC 结果。
- 哪些结论是由实验支持的，哪些只是理论解释。
```

## 18. 阶段 10：最终报告整合、编译和质量检查

目标：统一全文、补齐表格图注、检查 TeX 编译和 PDF 交付质量。

是否可并行：不建议并行。该阶段需要一个 Codex 会话统一口径。

写入范围：

- 允许修改：`PPO/main.tex`
- 允许读取：所有代码、图表、表格、日志
- 不要修改算法代码，除非发现报告无法引用真实实现且用户同意回修

```text
请对 PPO/main.tex 做最终整合、编译和质量检查，使其满足 PPO/main.pdf 的任务要求。

前置条件：

- PPO 和 SAC 代码已实现。
- smoke test 已通过。
- 基础实验和消融实验已有结果或已明确缺失项。
- 图表和表格已生成。

请完成：

1. 结构检查：
   - PPO 代码补全问答是否完整。
   - PPO 关键公式是否完整。
   - PPO 实验设置是否有表格。
   - PPO implementation details 消融是否至少 3 项。
   - PPO 结果分析是否覆盖 PDF 的 4 个问题。
   - SAC 代码补全问答是否完整。
   - SAC 策略目标证明是否完整。
   - SAC 实验设置是否有表格。
   - SAC fixed temperature 是否有 5 个 alpha。
   - SAC 结果分析是否覆盖 critic loss、actor loss、entropy、Q value。
   - PPO 与 SAC 对比是否完整。
   - 总结反思是否完整。

2. 内容一致性检查：
   - 报告中的函数名、变量名、超参数名必须和代码一致。
   - 报告中的实验环境、seed、total_epoch 必须和实际运行一致。
   - 图表文件名必须真实存在。
   - 不要保留 TODO、空表格、空图注。

3. 语言质量：
   - 中文通顺。
   - 解释要具体，贴合代码和实验。
   - 不写虚假过强结论。
   - 如果某些实验结果缺失，明确说明并给出原因。

4. 编译：
   - 尝试用 xelatex 编译 main.tex。
   - 判断成功以退出码和生成 PDF 为准。
   - 如果 MiKTeX 出现 log4cxx 权限噪声但 PDF 正常生成，可记录为非致命。

5. 交付检查：
   - 确认最终 PDF 存在。
   - 确认图表显示正常。
   - 确认表格没有空白关键字段。

完成后请汇报：

- 修改了哪些章节。
- 编译命令和结果。
- 最终 PDF 路径。
- 仍缺失或不确定的实验结果。
- 对照 main.pdf 的完成度清单。
```

## 19. 专用提示词：只做代码审查

用途：在实现完成后，让另一个 Codex 会话只审查，不改代码。

是否可并行：可以和实验调度并行，但最好在 smoke test 前后各审一次。

写入范围：不改文件。

```text
请对 PPO/rlfromscratch 中 PPO 和 SAC 的实现做代码审查。

本阶段不要修改文件，只输出问题清单。

重点审查：

1. PPO:
   - ratio 是否用 new_log_probs - old_log_probs。
   - clipped objective 对 advantage 正负是否正确。
   - actor loss 符号是否正确。
   - critic loss 和 value clipping 是否正确。
   - entropy loss 符号是否正确。
   - collect_traj=true 是否用 masks 去除 padding。
   - collect_traj=false 是否正确处理 ReplayBuffer 的有效长度。
   - advantage normalization 是否只作用于有效样本。
   - Result 是否重复添加同名 metric。

2. SAC:
   - target_q 是否在 no_grad 中计算。
   - double critic 是否取 min。
   - critic target 是否包含 `alpha * next_log_prob`。
   - actor 是否重新采样当前策略动作。
   - actor loss 是否为 `alpha log_pi - Q`。
   - temperature 是否只在 learn_temp=true 时更新。
   - target network 更新 interval 是否正确。
   - rewards/dones/nstep_gamma shape 是否正确。

3. 通用：
   - device 转换是否一致。
   - tensor shape 是否稳定。
   - 是否存在 NaN 风险。
   - 是否有多余依赖或大范围无关重构。

输出格式：

- Findings first，按严重程度排序。
- 每条问题给出文件和行号。
- 如果没有发现问题，明确说没有发现阻塞问题，并列出剩余测试风险。
```

## 20. 专用提示词：只做实验缺口盘点

用途：训练跑了一部分后，判断还差哪些实验才能写报告。

是否可并行：可以和继续训练并行。

写入范围：不改文件，除非用户要求生成状态表。

```text
请盘点当前 PPO/SAC 实验完成情况，判断距离 main.pdf 要求还缺什么。

工作目录：

C:\coding\py\RL\PPO\rlfromscratch

请检查：

1. outputs/ 中已有 run。
2. figures/ 中已有图。
3. tables/ 中已有 CSV。
4. scripts/ 中已有实验脚本。
5. PPO/main.tex 中已填写和未填写的章节。

按 main.pdf 要求输出：

1. PPO 基础实验：
   - 哪些环境完成。
   - 哪些 seed 完成。
   - 是否有 reward 曲线。

2. PPO implementation details：
   - 已完成哪些消融变量。
   - 每个变量是否有 baseline 和 ablation。
   - 每个变量是否只改变了一个设置。

3. SAC 基础实验：
   - 哪些环境完成。
   - 哪些 seed 完成。
   - 是否有 reward 曲线。

4. SAC fixed temperature：
   - 哪些 alpha 完成。
   - 哪些环境完成。
   - 哪些 seed 完成。

5. 报告：
   - 哪些章节已经可写。
   - 哪些章节必须等实验结果。
   - 哪些章节可以用单 seed 结果先写但要标注限制。

输出格式：

- 完成度表格。
- 缺口优先级。
- 下一步最小补跑命令。
- 哪些实验可以并行补跑。
```

## 21. 推荐并行启动组合

### 组合 A：实现阶段

可以同时开 3 个 Codex 会话：

1. 会话 1：阶段 3A，PPO 代码实现。
2. 会话 2：阶段 3B，SAC 代码实现。
3. 会话 3：阶段 8A/8B 的理论公式初稿，但不要写实验结果。

注意：

- 会话 1 只改 `algorithm/ppo.py`。
- 会话 2 只改 `algorithm/sac.py`。
- 会话 3 如果写文件，建议写 Markdown 草稿，不要直接改 `main.tex`，避免冲突。

### 组合 B：验证阶段

可以同时开 2 个 Codex 会话：

1. 会话 1：阶段 4A，PPO smoke test。
2. 会话 2：阶段 4B，SAC smoke test。

注意：

- 如果只有一块 GPU，建议串行运行，避免错误和资源占用互相干扰。
- 两边如果都需要修代码，仍然各自只改自己的算法文件。

### 组合 C：训练阶段

可以同时开多个训练会话：

1. PPO Hopper seed=0。
2. PPO Walker2d seed=0。
3. PPO HalfCheetah seed=0。
4. SAC Hopper seed=0。
5. SAC Walker2d seed=0。
6. SAC HalfCheetah seed=0。

注意：

- 真实并行数量取决于 GPU/CPU。
- 每个 run 的 `experiment_name` 必须唯一。
- 优先保证每个环境 seed=0 都有结果，再补 seed=1/2。

### 组合 D：分析阶段

可以同时开 3 个 Codex 会话：

1. 会话 1：阶段 9A，PPO 结果分析。
2. 会话 2：阶段 9B，SAC 结果分析。
3. 会话 3：阶段 7，日志画图与表格补齐。

注意：

- 结果分析不能编造缺失数据。
- 最后必须由阶段 10 单独统一整合。

## 22. 最低质量红线

无论使用哪个阶段提示词，最终都不能低于这些标准：

1. 代码层面：
   - `ppo.py` 和 `sac.py` 不能留下 `NotImplementedError`。
   - smoke test 必须至少各通过一次。
   - loss 指标不能明显 NaN。

2. 实验层面：
   - 至少 3 个环境。
   - PPO 至少 3 个 implementation details。
   - SAC 至少 5 个 fixed temperature。
   - seed 数不足时必须在报告中说明。

3. 报告层面：
   - 每个 PDF 问题都要有对应回答。
   - 公式、代码变量、实验图表要一致。
   - 不编造实验数值。
   - 最终 TeX 或 Markdown 交付物要能打开阅读。

4. 并行层面：
   - 并行会话不得同时改同一个文件。
   - 实验 run 的日志目录不得重名。
   - 最终整合只能由一个会话收口。
