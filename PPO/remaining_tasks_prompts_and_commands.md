# PPO/SAC 剩余任务提示词与实验命令

本文档针对当前 `PPO/main.pdf` 的实际缺口编写。目标是补齐实验、统计、报告内容和 PDF 交付质量，并尽可能安全地并行推进。

## 1. 当前缺口与完成标准

| 编号 | 缺口 | 完成标准 | 必须性 |
|---|---|---|---|
| E0 | 运行环境需要最终复核 | Python、PyTorch、Gymnasium、MuJoCo、TensorBoard 可用，两个入口能启动 | 必须 |
| E1 | PPO baseline 只有 seed=0 | 三环境补齐 seed=1、2，按三个 seed 汇总均值和标准差 | 完整统计必需 |
| E2 | PPO 三项消融只有 10 epoch | Hopper-v5 上按正式 1500 epoch 重跑，推荐 seed=0、1、2 | 必须 |
| E3 | SAC baseline 缺两个环境且 Hopper 只是短跑 | 三环境完成正式训练，推荐 seed=0、1、2 | 必须 |
| E4 | SAC 五档 temperature 只有 step 0 | 五个 alpha 产生完整 reward 和训练诊断曲线 | 必须 |
| A1 | 缺多 seed 均值和方差 | 生成均值曲线、标准差阴影和完整 summary 表 | 必须 |
| R1 | 报告引用旧短跑快照 | 全部数值、配置和结论与最新日志一致 | 必须 |
| P1 | PDF 中文字体不可移植且存在溢出 | 标准渲染器显示全部中文，字体嵌入，逐页无裁切 | 必须 |
| Q1 | 缺最终逐项验收 | 对照 `completion_plan.md` 第 18 节逐项给出证据 | 必须 |

## 2. 最大并行执行图

```text
E0 环境复核
├─ 训练队列 A：E1 PPO baseline seed 1/2
├─ 训练队列 B：E2 PPO 正式消融
├─ 训练队列 C：E3 SAC baseline
├─ 训练队列 D：E4 SAC temperature
└─ CPU/文档队列：P1 PDF 字体与静态排版修复

E1 + E2 + E3 + E4 全部完成
└─ A1 日志校验、汇总、均值/方差、重新画图
   └─ R1 最终报告数据整合
      └─ Q1 编译、逐页渲染、最终验收
```

并行规则：

- P1 可与全部训练并行，因为它只修字体和静态排版，不填写最终实验数值。
- E1、E2、E3、E4 的实验名互不冲突，可以并行。
- 单 GPU 不建议同时启动四个调度器；应一次启动一个调度器，在脚本内部使用 `-Parallel -MaxParallel 2` 或 `3`。
- 多 GPU 可在独立 PowerShell 窗口中设置不同的 `CUDA_VISIBLE_DEVICES`，同时启动四个训练队列。
- A1 必须等待全部正式训练结束；R1 必须等待 A1。
- 不得让两个会话同时修改 `main.tex`。P1 和 R1 必须串行合并。

## 3. 所有 Codex 会话共用提示词

将下面内容附在每个专用提示词之前。

```text
工作区是 C:\coding\py\RL，目标项目是 C:\coding\py\RL\PPO。

请遵守以下规则：
1. 开始前阅读 PPO/completion_plan.md、PPO/main.tex 和本任务涉及的脚本/代码。
2. 不得编造实验结果，只引用真实 TensorBoard event、Hydra config、CSV 和图片。
3. 保留用户已有修改，不清理或覆盖不属于本任务的文件。
4. 实验必须使用唯一 experiment_name 和 Hydra 时间戳输出目录。
5. 未经明确要求，不修改 algorithm/ppo.py 或 algorithm/sac.py。
6. 正式实验前先 dry run，核对环境、seed、total_epoch、日志间隔和输出目录，再添加 -Run。
7. 训练结束后检查退出码、stderr、event、模型、reward 点数及 NaN/Inf。
8. 涉及 main.tex 时，禁止与另一个修改 main.tex 的会话并行。
9. 最终汇报执行命令、成功和失败的 run、输出路径、验证证据和剩余缺口。
10. 若发现脚本或日志问题，先定位根因，只做完成任务所需的最小修改。
```

## 4. E0：环境和资源复核

### 专用提示词

```text
请只做 PPO/SAC 正式训练前的环境复核，不启动长训练。

检查：
1. Python、PyTorch、CUDA、Gymnasium、MuJoCo 和 TensorBoard 是否可用。
2. Hopper-v5、Walker2d-v5、HalfCheetah-v5 是否都能创建、reset、step 和 close。
3. run_ppo.py、run_sac.py 能否通过最小 smoke test。
4. PPO smoke test 是否记录 reward、actor/critic loss、entropy、ratio、clip fraction、KL。
5. SAC smoke test 是否记录 reward、actor/critic loss、entropy、alpha、Q、target Q、TD error。
6. 检查 GPU 显存和 CPU 核数，给出 MaxParallel 建议值。

不要修改算法实现，除非 smoke test 暴露出确定的阻塞错误。输出复核报告，并明确能否进入正式训练。
```

### 检查命令

```powershell
Set-Location C:\coding\py\RL\PPO\rlfromscratch

python --version
python -c "import torch, gymnasium, tensorboard; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('gymnasium', gymnasium.__version__)"
python -c "import gymnasium as gym; names=['Hopper-v5','Walker2d-v5','HalfCheetah-v5']; [(lambda e: (print(n, e.observation_space, e.action_space), e.reset(seed=0), e.step(e.action_space.sample()), e.close()))(gym.make(n)) for n in names]"
nvidia-smi
```

PPO smoke test：

```powershell
python run_ppo.py algorithm=ppo env=mujoco env.name=Hopper-v5 seed=900 `
  experiment_name=smoke-PPO-Hopper-v5-seed-900 `
  total_epoch=3 interact_per_epoch=16 `
  algorithm.update_epochs=1 algorithm.minibatch_size=16 `
  use_tensorboard=true use_swanlab=false use_wandb=false `
  train_log_interval=1 test_interval=2 save_interval=1000
```

SAC smoke test：

```powershell
python run_sac.py algorithm=sac env=mujoco env.name=Hopper-v5 seed=901 `
  experiment_name=smoke-SAC-Hopper-v5-seed-901 `
  total_epoch=200 start_train_step=20 interact_per_epoch=1 `
  update_step_per_epoch=1 algorithm.batch_size=64 `
  algorithm.learn_temp=false algorithm.init_temp=0.2 `
  use_tensorboard=true use_swanlab=false use_wandb=false `
  train_log_interval=20 test_interval=100 save_interval=1000
```

## 5. E1：补齐 PPO baseline 的 seed=1、2

并行属性：6 个 run 相互独立。单 GPU 推荐 `MaxParallel=2`，显存充足可用 `3`；可与 P1 并行。

### 专用提示词

```text
请补齐 PPO baseline 的 seed=1、2。

范围：
- 环境为 Hopper-v5、Walker2d-v5、HalfCheetah-v5。
- 只运行 seed=1、2，保留现有 seed=0。
- 必须使用 scripts/run_ppo_baseline_mujoco.ps1 中各环境的正式配置。
- 不修改 PPO 算法代码。

先 dry run，确认共 6 个唯一 run。正式运行后检查调度器 stderr、Hydra config、TensorBoard event、模型文件和多个测试 reward 点；确认 loss、ratio、clip_fraction、approx_kl 都是有限数。训练完成前不要修改 main.tex 或写实验结论。
```

### Dry run

```powershell
Set-Location C:\coding\py\RL\PPO\rlfromscratch
& .\scripts\run_ppo_baseline_mujoco.ps1 `
  -Seeds @(1,2) `
  -Environments @("Hopper-v5","Walker2d-v5","HalfCheetah-v5") `
  -Parallel -MaxParallel 3
```

### 正式运行

```powershell
& .\scripts\run_ppo_baseline_mujoco.ps1 `
  -Seeds @(1,2) `
  -Environments @("Hopper-v5","Walker2d-v5","HalfCheetah-v5") `
  -Parallel -MaxParallel 3 `
  -Run
```

## 6. E2：把 PPO 三项消融升级为正式多 seed 实验

并行属性：12 个唯一 run。每个 seed 一条共享 all-true baseline，加三条单变量关闭实验。旧实验只有 10 epoch，因此必须使用 `-Force`。

### 专用提示词

```text
请重跑 PPO implementation details 正式消融。

实验设计：
- 环境固定 Hopper-v5。
- seed=0、1、2。
- total_epoch=1500，interact_per_epoch=256，update_epochs=5，minibatch_size=256。
- 三项为 obs_norm、return_scaling、advan_norm。
- A 组为三项全开；B 组每次只关闭一项。
- 同一 env/seed 的 A 组必须在三项对照中复用。

旧 total_epoch=10 记录不能作为正式结果，命令必须带 -Force。验证 12 个 run 的配置、event、模型和 reward 曲线，不得混用不同 seed 或训练长度。
```

### Dry run

```powershell
Set-Location C:\coding\py\RL\PPO\rlfromscratch
& .\scripts\run_ppo_impl_details_ablation.ps1 `
  -Plan better `
  -Environments @("Hopper-v5") `
  -Seeds @(0,1,2) `
  -Details @("obs_norm","return_scaling","advan_norm") `
  -TotalEpoch 1500 -InteractPerEpoch 256 `
  -UpdateEpochs 5 -MinibatchSize 256 `
  -Force -Parallel -MaxParallel 3
```

### 正式运行

```powershell
& .\scripts\run_ppo_impl_details_ablation.ps1 `
  -Plan better `
  -Environments @("Hopper-v5") `
  -Seeds @(0,1,2) `
  -Details @("obs_norm","return_scaling","advan_norm") `
  -TotalEpoch 1500 -InteractPerEpoch 256 `
  -UpdateEpochs 5 -MinibatchSize 256 `
  -Force -Parallel -MaxParallel 3 `
  -Run
```

## 7. E3：完成 SAC 三环境 baseline

完整统计方案为 9 个 run。SAC 训练较长，单 GPU 推荐 `MaxParallel=2`；算力有限时先跑 seed=0，但这不能生成跨 seed 方差。

### 专用提示词

```text
请完成 SAC baseline 正式实验。

矩阵：
- Hopper-v5、Walker2d-v5、HalfCheetah-v5。
- seed=0、1、2。
- total_epoch=1500000。
- batch_size=256，buffer_size=1000000。
- learn_temp=false，init_temp=0.2。
- actor_lr=critic_lr=3e-4，target_update_tau=0.005。
- test_interval=train_log_interval=10000。

现有 Hopper-v5-SAC 短跑不能替代正式 SAC-baseline-* 运行。完成后验证所有环境和 seed 都有 reward、critic loss、actor loss、entropy、alpha、Q、target Q 和 TD error。
```

### Dry run：完整统计方案

```powershell
Set-Location C:\coding\py\RL\PPO\rlfromscratch
& .\scripts\run_sac_baseline_mujoco.ps1 `
  -Seeds @(0,1,2) `
  -Environments @("Hopper-v5","Walker2d-v5","HalfCheetah-v5") `
  -TotalEpoch 1500000 `
  -Parallel -MaxParallel 3
```

### 正式运行：完整统计方案

```powershell
& .\scripts\run_sac_baseline_mujoco.ps1 `
  -Seeds @(0,1,2) `
  -Environments @("Hopper-v5","Walker2d-v5","HalfCheetah-v5") `
  -TotalEpoch 1500000 `
  -Parallel -MaxParallel 3 `
  -Run
```

### 算力不足时的最低交付命令

```powershell
& .\scripts\run_sac_baseline_mujoco.ps1 `
  -Seed0Only `
  -Environments @("Hopper-v5","Walker2d-v5","HalfCheetah-v5") `
  -TotalEpoch 1500000 `
  -Parallel -MaxParallel 3 `
  -Run
```

## 8. E4：重跑 SAC fixed-temperature 消融

推荐正式方案为 Hopper-v5、5 个 alpha、3 个 seed，共 15 个 run。最低交付为 5 个 alpha、seed=0，共 5 个 run。旧记录只有 step 0，因此必须带 `-Force`。

### 专用提示词

```text
请重跑 SAC fixed-temperature 消融，替换当前只有 step 0 的无效结果。

设置：
- 环境 Hopper-v5。
- alpha/init_temp 为 0.05、0.1、0.2、0.5、1.0。
- learn_temp=false。
- 推荐 seed=0、1、2。
- total_epoch=1500000。
- test_interval=train_log_interval=10000。
- 其他超参数在所有 alpha 之间保持一致。

正式命令必须带 -Force。验证每个 alpha 都有多个 reward 点，以及 actor loss、critic loss、entropy、alpha、q_mean、target_q_mean、td_error。满足这些条件后才能比较收敛速度、最终性能和稳定性。
```

### Dry run：推荐 15-run 方案

```powershell
Set-Location C:\coding\py\RL\PPO\rlfromscratch
& .\scripts\run_sac_fixed_temp_ablation.ps1 `
  -Plan full `
  -Environments @("Hopper-v5") `
  -Seeds @(0,1,2) `
  -Alphas @("0.05","0.1","0.2","0.5","1.0") `
  -TotalEpoch 1500000 `
  -Force -Parallel -MaxParallel 3
```

### 正式运行：推荐 15-run 方案

```powershell
& .\scripts\run_sac_fixed_temp_ablation.ps1 `
  -Plan full `
  -Environments @("Hopper-v5") `
  -Seeds @(0,1,2) `
  -Alphas @("0.05","0.1","0.2","0.5","1.0") `
  -TotalEpoch 1500000 `
  -Force -Parallel -MaxParallel 3 `
  -Run
```

### 算力不足时的最低交付命令

```powershell
& .\scripts\run_sac_fixed_temp_ablation.ps1 `
  -Plan minimal `
  -Environments @("Hopper-v5") `
  -Seeds @(0) `
  -Alphas @("0.05","0.1","0.2","0.5","1.0") `
  -TotalEpoch 1500000 `
  -Force -Parallel -MaxParallel 3 `
  -Run
```

### 可选跨环境完整矩阵

下列命令会产生 45 个长跑，仅在资源充足时使用：

```powershell
& .\scripts\run_sac_fixed_temp_ablation.ps1 `
  -Plan full `
  -Environments @("Hopper-v5","Walker2d-v5","HalfCheetah-v5") `
  -Seeds @(0,1,2) `
  -Alphas @("0.05","0.1","0.2","0.5","1.0") `
  -TotalEpoch 1500000 `
  -Force -Parallel -MaxParallel 3 `
  -Run
```

## 9. 多 GPU 并行启动示例

每个代码块在独立 PowerShell 窗口运行。

```powershell
# GPU 0：PPO baseline
$env:CUDA_VISIBLE_DEVICES = "0"
Set-Location C:\coding\py\RL\PPO\rlfromscratch
& .\scripts\run_ppo_baseline_mujoco.ps1 -Seeds @(1,2) -Parallel -MaxParallel 3 -Run
```

```powershell
# GPU 1：PPO 消融
$env:CUDA_VISIBLE_DEVICES = "1"
Set-Location C:\coding\py\RL\PPO\rlfromscratch
& .\scripts\run_ppo_impl_details_ablation.ps1 `
  -Plan better -Environments @("Hopper-v5") -Seeds @(0,1,2) `
  -TotalEpoch 1500 -Force -Parallel -MaxParallel 3 -Run
```

```powershell
# GPU 2：SAC baseline
$env:CUDA_VISIBLE_DEVICES = "2"
Set-Location C:\coding\py\RL\PPO\rlfromscratch
& .\scripts\run_sac_baseline_mujoco.ps1 `
  -Seeds @(0,1,2) -TotalEpoch 1500000 -Parallel -MaxParallel 3 -Run
```

```powershell
# GPU 3：SAC temperature
$env:CUDA_VISIBLE_DEVICES = "3"
Set-Location C:\coding\py\RL\PPO\rlfromscratch
& .\scripts\run_sac_fixed_temp_ablation.ps1 `
  -Plan full -Environments @("Hopper-v5") -Seeds @(0,1,2) `
  -Alphas @("0.05","0.1","0.2","0.5","1.0") `
  -TotalEpoch 1500000 -Force -Parallel -MaxParallel 3 -Run
```

## 10. E5：训练监控、失败恢复和结果验收

### 专用提示词

```text
请监控当前 PPO/SAC 正式实验直到所有计划 run 进入终态。

要求：
1. 读取 outputs/_scheduler 下最新 status、stdout、stderr、matrix 或 unique_runs。
2. 检查活跃 Python 进程、GPU 显存、stderr 中的 Traceback/Error/NaN/Inf。
3. 暂时没有新日志不是失败；必须结合进程状态和文件更新时间判断。
4. 对失败 run 记录 experiment_name、退出码、最后错误和精确重跑命令。
5. 不删除旧 run，不修改成功 run。
6. 逐个验证 .hydra/config.yaml、TensorBoard event、best_model.pth 或 newest_model.pth。
7. 报告计划数、成功数、失败数和缺指标数。

除非定位到确定的代码错误，否则不要修改算法文件；单个 run 失败时只重跑该 run。
```

### 常用只读命令

```powershell
Set-Location C:\coding\py\RL\PPO\rlfromscratch

Get-Process python -ErrorAction SilentlyContinue |
  Select-Object Id,CPU,StartTime,Path

Get-ChildItem .\outputs\_scheduler -Recurse -File |
  Sort-Object LastWriteTime -Descending |
  Select-Object -First 30 FullName,Length,LastWriteTime

Get-ChildItem .\outputs\_scheduler -Recurse -Filter "*.stderr.log" |
  Select-String -Pattern "Traceback|Error executing job|Exception|NaN|Inf"

nvidia-smi
```

## 11. A1：日志汇总、数据质量检查和重绘图表

依赖：必须等待 E1、E2、E3、E4 的正式 run 全部结束。

### 专用提示词

```text
请基于 PPO/rlfromscratch/outputs 中最新的正式实验重新汇总结果。

任务：
1. 运行 scripts/summarize_tb_logs.py，优先使用 test reward。
2. 相同 experiment_name 必须选择训练步数最多的有效 run，避免旧短跑。
3. 检查四个 summary、all_scalar_metrics、missing_runs、missing_metrics。
4. 核对环境、seed、setting、total_epoch、reward 点数和训练指标点数。
5. 检查标量是否为有限数，是否存在 NaN/Inf。
6. 多 seed 曲线画均值和标准差阴影；表格至少含最终回报均值、标准差、最好回报和有效 seed 数。
7. SAC temperature 图必须是训练后的多点曲线，不能再次生成只有 step 0 的空图。
8. 若脚本不能正确区分旧短跑和正式 run，最小修改脚本并验证。

允许修改 scripts/summarize_tb_logs.py、figures 和 tables；不要修改 main.tex。汇报每组有效 run 数和剩余缺口。
```

### 汇总命令

```powershell
Set-Location C:\coding\py\RL\PPO\rlfromscratch
python -B .\scripts\summarize_tb_logs.py `
  --outputs-dir .\outputs `
  --figures-dir .\figures `
  --tables-dir .\tables `
  --curve-source test
```

### 汇总后检查

```powershell
Import-Csv .\tables\missing_runs.csv | Format-Table -AutoSize

Import-Csv .\tables\missing_metrics.csv |
  Format-Table algorithm,group,environment,seed,setting,status,missing_metrics -AutoSize

Import-Csv .\tables\ppo_baseline_summary.csv |
  Where-Object status -eq "ok" |
  Format-Table environment,seed,total_epoch,reward_mean_points,reward_mean_final -AutoSize

Import-Csv .\tables\sac_baseline_summary.csv |
  Where-Object status -eq "ok" |
  Format-Table environment,seed,total_epoch,reward_mean_points,actor_loss_points,critic_loss_points -AutoSize

Import-Csv .\tables\sac_temperature_summary.csv |
  Where-Object status -eq "ok" |
  Format-Table environment,seed,setting,total_epoch,reward_mean_points,actor_loss_points,critic_loss_points,entropy_points -AutoSize
```

## 12. P1：修复 PDF 中文字体和静态排版

并行属性：可在长训练期间执行，但不要填写或改写最终实验数值。

### 专用提示词

```text
请修复 PPO/main.tex 的 PDF 可移植性和静态排版问题。

已知问题：
- 当前 main.pdf 在标准 Poppler 渲染器中中文大面积消失。
- pdffonts 没有可靠显示已嵌入的 CJK 正文字体，并出现 Adobe-GB1/CJK 映射错误。
- 多处长代码行、路径和表格越过页边距。
- SAC temperature 空图是数据问题，不要伪造曲线。

要求：
1. 检查可用 CJK 字体，显式设置可嵌入字体，不依赖查看器字体回退。
2. 用 xelatex 编译，并用 pdffonts 确认 CJK 字体 emb=yes。
3. 用 pdftoppm 渲染全部页面为 PNG，逐页检查中文、公式、表格、图注、页码和边距。
4. 修复所有 overfull hbox；长路径使用可换行 path/url，宽表使用 tabularx、longtable、缩小字号或重组列。
5. 不改变任何实验数值和结论，只处理字体、宏包、换行、表格和版式。
6. 不与其他修改 main.tex 的会话并行。

验收标准是标准渲染器中全部中文可读、字体已嵌入、任何页面都没有裁切、重叠或溢出。
```

### 编译与字体检查

```powershell
Set-Location C:\coding\py\RL\PPO

xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex

pdfinfo .\main.pdf
pdffonts .\main.pdf

New-Item -ItemType Directory -Force -Path ..\tmp\pdfs\ppo_layout_check | Out-Null
pdftoppm -png -r 144 .\main.pdf ..\tmp\pdfs\ppo_layout_check\page
```

## 13. R1：用正式数据更新实验结果和总结

依赖：必须等待 A1。若 P1 已修改 `main.tex`，本任务必须在其后串行执行。

### 专用提示词

```text
请用最新正式实验结果更新 PPO/main.tex。

数据源只能是最新 summary、all_scalar_metrics.csv、四张图、对应 Hydra config 和 TensorBoard event。

更新：
1. PPO baseline：三环境、三 seed 的均值、标准差、最好回报、趋势和异常波动。
2. PPO implementation details：三项 A/B 的多 seed 结果和不确定性。
3. SAC baseline：三环境正式结果，覆盖 reward、critic/actor loss、entropy、Q、TD error。
4. SAC temperature：五个 alpha 的多点、多 seed 对比。
5. PPO 与 SAC：只做交互量和评测口径可比的比较。
6. 总结与反思：删除已补齐的“缺失实验”描述，保留真实限制。
7. 所有数值必须能追溯到 CSV，不得猜测或手工编造。

禁止修改算法代码和原始日志。完成后列出各章节的数据来源。
```

## 14. Q1：最终编译、逐页检查和验收

依赖：必须等待所有实验、A1、P1、R1 完成。

### 专用提示词

```text
请对 PPO 项目做最终只读验收。

步骤：
1. 对照 PPO/completion_plan.md 第 18 节逐项检查。
2. 检查 ppo.py、sac.py 无 TODO/NotImplementedError，并通过语法编译。
3. 检查 smoke test 和正式实验的真实证据。
4. 检查三 baseline 环境、三项 PPO 消融、五个 SAC alpha、多 seed 统计。
5. 检查四张图和四张 summary，不得有空图、单 step 伪曲线、NaN/Inf 或缺失关键字段。
6. 连续编译两次 main.tex，检查退出码、undefined reference、overfull hbox。
7. 渲染 main.pdf 全部页面并逐页查看。
8. 用 pdffonts 确认 CJK 字体已嵌入。
9. 检查报告每个数字、环境、seed、total_epoch 与真实日志一致。

输出“通过/不通过/证据”验收表。只有所有必做项通过时才能声明任务全部完成。
```

### 最终命令

```powershell
Set-Location C:\coding\py\RL\PPO

rg -n "TODO|NotImplementedError|FIXME" `
  .\rlfromscratch\algorithm\ppo.py `
  .\rlfromscratch\algorithm\sac.py

python -m py_compile `
  .\rlfromscratch\algorithm\ppo.py `
  .\rlfromscratch\algorithm\sac.py

xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex

rg -n "Overfull|undefined|Error|Warning" .\main.log
pdfinfo .\main.pdf
pdffonts .\main.pdf

New-Item -ItemType Directory -Force -Path ..\tmp\pdfs\ppo_final | Out-Null
pdftoppm -png -r 160 .\main.pdf ..\tmp\pdfs\ppo_final\page
```

## 15. 推荐执行顺序

### 单 GPU

1. E0。
2. 启动 P1，同时开始训练队列。
3. 依次执行 E1、E2、E3、E4；每个脚本内部使用 `MaxParallel=2` 或 `3`。
4. A1。
5. R1。
6. Q1。

### 四张独立 GPU

1. E0。
2. E1、E2、E3、E4 各占一张 GPU 并行，同时启动 P1。
3. 全部训练结束后运行 A1。
4. 串行运行 R1。
5. Q1。

### 算力不足的最低交付

1. PPO 保留现有三环境 seed=0 baseline。
2. PPO 三项消融至少重跑 Hopper-v5 seed=0 的正式 1500 epoch。
3. SAC 三环境 baseline 至少完成 seed=0。
4. SAC 五个 alpha 至少完成 Hopper-v5 seed=0 的正式长跑。
5. 报告明确全部曲线为单 seed，不声称已有跨 seed 方差。
6. PDF 字体和排版必须修复，不能因算力不足而跳过。

## 16. 最终交付物

- `PPO/rlfromscratch/outputs/`：正式 run、Hydra config、event 和模型。
- `PPO/rlfromscratch/tables/`：四张 summary、`all_scalar_metrics.csv`、`missing_runs.csv`、`missing_metrics.csv`。
- `PPO/rlfromscratch/figures/`：四张最新 reward 图。
- `PPO/main.tex`：与最新数据一致。
- `PPO/main.pdf`：中文字体嵌入、逐页可读、无溢出。
