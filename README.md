# 运行说明

## 1. 环境配置

需要 Python 3.10+、PyTorch（含 Muon）、MuJoCo、MJWarp、Warp、NumPy、PyYAML；评测/导出按需安装 TensorBoard、ONNX、ONNX Runtime。

启动脚本按 `MIMIC_PYTHON` → `.venv/bin/python` → `python3` 的顺序查找环境：

```bash
export MIMIC_PYTHON=/path/to/venv/bin/python
```

## 2. 资产与数据放置

仓库仅含代码与配置。部署到新机器时，将仓库目录与 `assets/`、原始动作目录放在同一父目录下（仓库目录名不限）：

```text
<父目录>/
├── assets/
│   ├── g1/meshes/               # G1 网格（仓库内 scene.xml 通过软链接引用）
│   ├── roban/                   # mjcf/biped_s17_verified_handball_fixedhead.xml 与 meshes/
│   ├── t800/                    # xml/serial_t800_tpose_mjcf.xml 与 meshes/、texture/
│   ├── h2_description/          # H2_stl_mimic.xml 与网格（5 机配置需要）
│   ├── fourier_gr3/             # mjcf/gr3v2_1_1_mimic.xml 与网格（5 机配置需要）
│   └── <新增机型>/               # 扩展机型 MJCF 与网格
├── g1_50hz/csv/                 # G1 原始 50 Hz 动作（仅 Stage 1 重打包时需要）
├── roban_50hz/                  # Roban 原始 50 Hz 动作（仅 Stage 1 重打包时需要）
├── T800/                        # T800 原始 50 Hz 动作（仅 Stage 1 重打包时需要）
├── Unitree_H2/                  # H2 原始 50 Hz 动作（5 机 Stage 1 重打包时需要）
├── Fourier_GR3/                 # GR3 原始 50 Hz 动作（5 机 Stage 1 重打包时需要）
├── <新增机型动作目录>/            # 扩展机型原始 50 Hz 动作（与配置的 source_dir 对应）
└── <仓库目录>/
    ├── stage1/                  # 数据整理与打包配置与入口（3 机 config.yaml / 5 机 config_5robots.yaml）
    ├── stage2/                  # 主训练配置与入口（3 机 config.yaml / 5 机 config_5robots.yaml）
    ├── stage3/                  # 后训练配置与入口（当前仅支持 roban）
    ├── configs/robots/          # 各机型配置（g1 / roban / t800 / h2 / gr3）
    ├── multi_robot_mimic/       # 训练与评测代码
    ├── data/seed/               # 清单及打包分片（all_50hz/、all_50hz_5r/ 等）
    └── runs/                    # 输出权重与日志
```

- 已有打包好的 `data/seed/all_50hz/`（或 `all_50hz_5r/`）时，只需放置对应机型的 `assets/` 与打包分片即可直接跑 Stage 2 / Stage 3，无需拷贝原始 50 Hz 动作目录。
- 默认配置以仓库根目录为基准按相对路径查找 `../assets/...` 与 `../<动作目录>`；`multi_robot_mimic/assets/g1/assets` 软链接指向 `../../../../assets/g1/meshes`，因此仓库目录必须与 `assets/` 同级。

## 3. 运行命令

### 3 机型（G1 / Roban / T800）

```bash
# Stage 1: 将原始 50 Hz 动作整理打包为训练分片（已有 data/seed/all_50hz/ 可跳过）
bash stage1/run.sh pack --output data/seed/all_50hz --shards 128 --workers 8

# Stage 2: 主训练（双卡）
CUDA_VISIBLE_DEVICES=0,1 bash stage2/run.sh --output runs/stage2_run

# Stage 3: 基于 Stage 2 检查点续训（起身/抗推与恢复预测）
CUDA_VISIBLE_DEVICES=0,1 bash stage3/run.sh getup \
    --resume runs/stage2_run/checkpoints/iter_076000.pt \
    --output runs/stage3_a

CUDA_VISIBLE_DEVICES=0,1 bash stage3/run.sh forecast \
    --resume runs/stage3_a/checkpoint.pt \
    --output runs/stage3_b
```

### 5 机型（G1 / Roban / T800 / H2 / GR3）

```bash
# Stage 1: 打包 5 机分片（--reuse-packed 可硬链接复用已有 3 机分片，仅打包新增机型）
bash stage1/run.sh pack --config stage1/config_5robots.yaml \
    --output data/seed/all_50hz_5r \
    --reuse-packed data/seed/all_50hz/index.json \
    --shards 128 --workers 8

# Stage 2: 主训练（双卡，已默认启用每机 2048 环境与 FP16 主机缓存）
CUDA_VISIBLE_DEVICES=0,1 bash stage2/run.sh \
    --config stage2/config_5robots.yaml --output runs/stage2_5robots_run
```

> **Stage 3 限制说明**：当前代码写死了 Stage 3 仅针对 `roban` 一台生效（`multi_robot_mimic/train.py` 中 `active_ids = ["roban"]`、`config.py` 校验 `robots` 必须包含 `roban`、`eval_getup.py` 仅评测 `roban`）。若从多机型 Stage 2 权重续训 Stage 3，需将 `stage3/config.yaml` 中的 `robots` 同步改为与检查点一致的完整列表（且包含 `roban`），但实际参与后训练更新的仍仅 `roban`；如需多机型共同进行 Stage 3，需先修改上述三处写死逻辑。

## 4. 扩展至更多机型（如 10 机型）

Stage 1、Stage 2、基准评测与 ONNX 导出均原生支持任意机型数，无需修改 Python 代码：

1. 将新增机型的 MJCF 与网格放入 `../assets/<robot>/`，将重定向后的 50 Hz 动作目录放入同级的 `../<动作目录>/`。
2. 参照 `configs/robots/t800.yaml`（`mjcf_armature`）或 `configs/robots/h2.yaml`（`joint_pd`）新增 `configs/robots/<id>.yaml`，并满足以下校验约束：
   - **`tracked` 顺序**：至少 14 个连杆，第 0 个必须是 `root_body`，前 14 个按固定顺序排（`root`, 左髋/膝/踝, 右髋/膝/踝, `torso`, 左肩/肘/腕, 右肩/肘/腕；头部可追加在后面），且 `torso`、`hands`（2 个）、`feet`（2 个）均须包含在 `tracked` 中。
   - **MJCF 关节**：第 0 个关节为绑定在 `root_body` 上的 `free` 关节，其余全部为受控 `hinge` 关节（不能含未驱动被动/手指关节），且每个受控关节满足 `pos="0 0 0"`、`qpos0 == 0`；使用 `control: mjcf_armature` 时须配置非零 `armature` 与 `actuatorfrcrange`。
   - **动作格式**：新增机型 `reference.format` 使用 `qpos_npz`（含 `qpos`、`robot_joint_names`/`joint_names`、`fps`）、`isaac_npz` 或 `robot_state`（`seed_csv` 仅限 `g1`），且打包后每个分片中每台机型至少包含 1 条动作（否则减小 `--shards`）。
3. 参照 `stage1/config_5robots.yaml` 新建打包配置，运行 Stage 1（可加 `--reuse-packed` 复用已打包机型）：
   ```bash
   bash stage1/run.sh pack --config stage1/config_10robots.yaml \
       --output data/seed/all_50hz_10r \
       --reuse-packed data/seed/all_50hz_5r/index.json \
       --shards 128 --workers 8
   ```
4. 参照 `stage2/config_5robots.yaml` 新建训练配置：
   - 按显存调整每台 `num_envs`（不少于卡数）；
   - 设置 `dataset.packed_index: data/seed/all_50hz_10r/index.json`；
   - 保持 `dataset.host_cache_dtype: float16`（需配合 `host_packed: true` 与 `cache_dtype: float16`），可将 CPU 共享 `host_cache` 体积减半（5 机约 29 GiB、10 机约 60 GiB）且与原有 FP16 取帧精度完全一致，避免内存不足触发读盘抖动；若主机可用内存仍装不下全量缓存，可关闭 `host_packed` 并调小 `shards_per_batch` 改用分批轮转。
5. Stage 3 当前仍仅支持 `roban`，见第 3 节说明。

## 5. 评测与导出

```bash
# 基准评测
"$MIMIC_PYTHON" -m multi_robot_mimic.eval_seed runs/stage2_run \
    --device cpu --clip-list data/seed/benchmark_29.json --exclude-head-tracking --tracking-errors

# 导出 ONNX
"${MIMIC_ONNX_PYTHON:-$MIMIC_PYTHON}" -m multi_robot_mimic.export \
    runs/stage3_b/checkpoint.pt --output runs/stage3_b/onnx --deployment
```

第三方复用代码许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
