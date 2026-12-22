# G1 SSR-V2 训练

基于 [Parkour MJLab](https://github.com/yhx1203/parkour_mjlab/tree/4d10c8ec70be2825a12a97155cf6670262172fc5) 的 G1 感知行走训练，参考 [SSR](https://arxiv.org/abs/2605.30770)。包含上下楼梯训练、特权地形扫描和深度噪声课程。

## 从零开始

使用 Linux x86_64、NVIDIA GPU 和支持 CUDA 12.8 的驱动。先确认 `nvidia-smi` 可用。系统需要 Bash、Git、curl、flock，以及 [uv](https://docs.astral.sh/uv/) 或带 venv 和 pip 的 Python 3.11。首次安装会下载数 GB 的 Python 和 CUDA 依赖，需要访问 PyPI 和 raw.githubusercontent.com。

```bash
git clone https://github.com/wanyu2211nini/g1-ssr-mjlab.git
cd g1-ssr-mjlab
bash scripts/ssr_dsw.sh smoke
```

脚本创建项目内的 `.venv`，安装依赖，从固定上游版本下载 36 个 G1 网格和 1 个 AMP 参考动作文件并核对 SHA-256。无需登录云平台、SwanLab 或提供预训练权重。已有文件校验失败会停止，请先备份并移走提示的文件再重试。

短测用 128 个环境训练 3 轮。看到 `logs/rsl_rl/g1_ssr_v2/*_smoke/model_2.pt` 后，可启动正式训练。正式训练从零初始化，不接着短测训练。

```bash
bash scripts/ssr_dsw.sh train
```

默认任务为 `Unitree-G1-SSR-V2`，单卡 1024 个环境、每轮 24 步、4 个 PPO 小批次、5 个学习周期，共 20000 轮，每 250 轮保存一次。最后一个文件为 `model_19999.pt`。每次运行的实际配置见输出目录下的 `params/`。

## 调整显存和任务

按需选择一条命令。增加小批次数可以减少单次更新的显存占用。大规模训练前建议先设 `ITERS=3` 验证机器配置。

```bash
# 显存紧张时
ENVS=512 BATCHES=8 bash scripts/ssr_dsw.sh train

# 原大显存单卡实验
ENVS=4096 BATCHES=4 bash scripts/ssr_dsw.sh train

# 独立测试纯地形扫描和深度噪声任务，从零开始计算课程
TASK=Unitree-G1-SSR-V2-PureTerrain-DepthNoise bash scripts/ssr_dsw.sh smoke
```

查看训练曲线：

```bash
.venv/bin/tensorboard --logdir logs/rsl_rl/g1_ssr_v2
```

## 可选的第二阶段

若要复现先训练基础策略再加入视觉噪声的流程，先完成上面的 20000 轮训练，再把 `SSR_SOURCE` 指向包含 `model_19999.pt` 的具体目录。将下面的示例目录替换为自己的训练目录。

```bash
SSR_SOURCE=logs/rsl_rl/g1_ssr_v2/你的时间戳_g1_v2 ENVS=1024 bash scripts/ssr_resume.sh C
```

A 组沿用原任务，B 组仅启用纯地形扫描，C 组同时启用纯地形扫描和渐进式视觉噪声。默认续训 5000 轮，沿用优化器的学习率。第二阶段脚本未指定 ENVS 时使用 4096 个环境。

## 资源与使用范围

本仓库仅提供仿真训练代码和配置。模型权重与下载的训练资源保留在本地。上游项目和第三方资源的许可见 [NOTICE](NOTICE)、[G1 许可](src/assets/robots/unitree_g1/LICENSE) 和 [相机代码来源](src/tasks/cref/sensors/SOURCE.md)。
