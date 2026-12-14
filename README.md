# Transformer 版全身运动跟踪与世界模型训练框架

本仓库为基于世界模型（World Model）与 Transformer 架构的全身运动跟踪训练与部署代码：Stage 2 采用 Cross-Attention（`xattn`）参考动作编码器搭配 MLP 动作解码器（`sensor_only: true`、`mixed_bf16`），Stage 3 从 Stage 2 检查点自动继承策略结构与观测布局，完成起身、抗推与恢复预测后训练。

## 1. 环境配置

需要 Python 3.10+、PyTorch（含 Muon 优化器）、MuJoCo、MJWarp、Warp、NumPy、PyYAML；评测与模型导出按需安装 TensorBoard、ONNX、ONNX Runtime。

启动脚本按 `MIMIC_PYTHON` → `.venv/bin/python` → `python3` 的顺序自动查找 Python 环境，也可显式指定：

```bash
export MIMIC_PYTHON=/path/to/venv/bin/python
```

## 2. 目录结构与数据放置

仓库仅包含代码与配置文件。部署到新环境时，将本仓库与 `assets/`、原始 50 Hz 动作目录放在同一父目录下（仓库目录名不限）：

```text
<父目录>/
├── assets/                      # MJCF 模型与网格资产目录
├── g1_50hz/csv/                 # 原始 50 Hz 参考动作（仅 Stage 1 重打包时需要）
├── roban_50hz/                  # 原始 50 Hz 参考动作（仅 Stage 1 重打包时需要）
├── T800/                        # 原始 50 Hz 参考动作（仅 Stage 1 重打包时需要）
├── Unitree_H2/                  # 原始 50 Hz 参考动作（使用扩展配置重打包时需要）
├── Fourier_GR3/                 # 原始 50 Hz 参考动作（使用扩展配置重打包时需要）
└── <仓库目录>/
    ├── stage1/                  # 数据整理与分片打包配置及入口脚本
    ├── stage2/                  # 主训练配置及入口脚本（默认 ref_encoder: xattn）
    ├── stage3/                  # 后训练配置及入口脚本（起身 / 抗推 / 恢复预测）
    ├── configs/robots/          # 资产与控制参数配置（YAML）
    ├── multi_robot_mimic/       # 核心训练、仿真、评测与导出代码
    ├── data/seed/               # 清单、基准列表及打包分片（all_50hz/ 等）
    └── runs/                    # 训练输出权重与日志
```

- 已有打包好的 `data/seed/all_50hz/`（或 `all_50hz_5r/`）分片时，只需放置 `assets/` 与打包分片即可直接运行 Stage 2 / Stage 3，无需拷贝原始 50 Hz 动作目录。
- 默认配置以仓库根目录为基准通过相对路径访问 `../assets/...` 与 `../<动作目录>`；`multi_robot_mimic/assets/g1/assets` 软链接指向 `../../../../assets/g1/meshes`，因此仓库目录需与 `assets/` 保持同级。

## 3. 运行命令

### 标准配置（`config.yaml`）

```bash
# Stage 1: 将原始 50 Hz 动作整理打包为训练分片（已有 data/seed/all_50hz/ 可跳过）
bash stage1/run.sh pack --output data/seed/all_50hz --shards 128 --workers 8

# Stage 2: Transformer 主训练（双卡，XAttn 参考编码器 + 世界模型）
CUDA_VISIBLE_DEVICES=0,1 bash stage2/run.sh --output runs/stage2_run

# Stage 3: 基于 Stage 2 检查点续训（起身/抗推与恢复预测）
CUDA_VISIBLE_DEVICES=0,1 bash stage3/run.sh getup \
    --resume runs/stage2_run/checkpoints/iter_076000.pt \
    --output runs/stage3_a

CUDA_VISIBLE_DEVICES=0,1 bash stage3/run.sh forecast \
    --resume runs/stage3_a/checkpoint.pt \
    --output runs/stage3_b
```

### 扩展配置（`config_5robots.yaml`）

```bash
# Stage 1: 打包扩展数据分片（--reuse-packed 可硬链接复用已有分片）
bash stage1/run.sh pack --config stage1/config_5robots.yaml \
    --output data/seed/all_50hz_5r \
    --reuse-packed data/seed/all_50hz/index.json \
    --shards 128 --workers 8

# Stage 2: 主训练（双卡，默认启用 2048 并发环境与 FP16 主机缓存）
CUDA_VISIBLE_DEVICES=0,1 bash stage2/run.sh \
    --config stage2/config_5robots.yaml --output runs/stage2_5robots_run
```

> **显存与主机内存提示**：`dataset.host_cache_dtype: float16`（配合 `host_packed: true` 与 `cache_dtype: float16`）可将 CPU 共享缓存体积减半且保持 FP16 取帧精度一致；若主机可用内存紧张，可关闭 `host_packed` 并调小 `shards_per_batch` 改用分批轮转。
>
> **Stage 3 说明**：当前后训练代码默认仅激活 `roban`（见 `train.py` 中的 `active_ids` 与 `eval_getup.py`）。从扩展配置权重续训 Stage 3 时，需保证 `stage3/config.yaml` 中的配置列表与检查点一致。

## 4. 新增资产配置说明

新增配置文件 `configs/robots/<id>.yaml` 时（可参照 `t800.yaml` 的 `mjcf_armature` 模式或 `h2.yaml` 的 `joint_pd` 模式），需满足以下校验约束：

1. **`tracked` 连杆顺序**：至少 14 个连杆，第 0 个为 `root_body`，前 14 个按固定顺序排列（`root`、左髋/膝/踝、右髋/膝/踝、`torso`、左肩/肘/腕、右肩/肘/腕；头部可追加在后），且 `torso`、`hands`（2 个）、`feet`（2 个）均须包含在 `tracked` 中。
2. **MJCF 关节约束**：第 0 个关节为绑定在 `root_body` 上的 `free` 关节，其余均为受控 `hinge` 关节（不含未驱动被动关节），且满足 `pos="0 0 0"`、`qpos0 == 0`；使用 `control: mjcf_armature` 时须配置非零 `armature` 与 `actuatorfrcrange`。
3. **参考动作格式**：`reference.format` 支持 `qpos_npz`（含 `qpos`、`robot_joint_names`/`joint_names`、`fps`）、`isaac_npz`、`robot_state`（`seed_csv` 仅用于 `g1`），打包后每个分片内须至少包含 1 条有效动作。

## 5. 评测与模型导出

```bash
# 基准评测（排除头部跟踪，输出完整跟踪误差）
"$MIMIC_PYTHON" -m multi_robot_mimic.eval_seed runs/stage2_run \
    --device cpu --clip-list data/seed/benchmark_29.json --exclude-head-tracking --tracking-errors

# 导出部署 ONNX
"${MIMIC_ONNX_PYTHON:-$MIMIC_PYTHON}" -m multi_robot_mimic.export \
    runs/stage3_b/checkpoint.pt --output runs/stage3_b/onnx --deployment
```

第三方复用代码许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
