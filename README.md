# AquaSAGE UIE

AquaSAGE 是一个面向水下图像增强的端到端系统，包含深度学习模型、传统增强兜底、FastAPI 后端、React/Vite 前端、AutoDL 训练脚本、Docker 镜像和离线部署脚本。系统依据 `docs/图像显著性增强算法.docx` 中的方法实现：多维视觉特征编码、显著性特征选择、多阶段渐进融合和拉普拉斯金字塔重建。

## 系统功能

- 单图增强：上传水下图像后输出增强图、对比滑杆、显著性热图和质量指标。
- 批量增强：多图上传后返回 ZIP，内含增强结果和 `manifest.json`。
- 双推理模式：有权重时可使用 `AquaSAGENet`；无权重时 `auto` 模式自动启用传统增强兜底。
- 指标面板：输出 UCIQE、UIQM、亮度变化和推理耗时；训练验证可扩展 PSNR/SSIM。
- 离线部署：联网机器构建 Docker 镜像并导出 tar，离线机器可 `docker load` 后一键运行。

## 方法与架构

`AquaSAGENet` 位于 `aquasage/models/aquasage_net.py`，核心结构如下：

- Stem：将 RGB 输入映射到统一特征空间。
- 级联 VFE：默认 4 个视觉特征提取阶段，每阶段包含 CNN、SSM、MLP、MSA 四分支。
- CNN 分支：3/5/7 多尺度深度可分离卷积与空洞卷积，用于局部纹理、边缘和细节恢复。
- SSM 分支：训练默认使用 Mamba/selective SSM 的四方向扫描，沿行/列正反四条路径建模长距离空间结构；无 GPU 扩展的推理环境可自动降级到纯 PyTorch gated scan。
- MLP 分支：全局池化与通道 MLP，实现通道感知和颜色通道重标定。
- MSA 分支：窗口多头自注意力，补充全局语义关系并控制显存。
- 显著性选择：`Concat -> GAP -> FC/MLP -> Sigmoid -> channel reweight -> 1x1 projection`，并输出可视化 saliency。
- 渐进融合：各阶段显著特征进入可微拉普拉斯金字塔，同层平均融合并逐层重建。
- 输出：对融合特征直接解码得到增强图像，保持与文档中的 `I_enhan = Ghat_0` 一致，不额外加入输入残差。

## 目录结构

```text
aquasage/          模型、推理、训练、指标、工具
backend/           FastAPI 服务与结果目录
frontend/          React/Vite 前端
configs/           模型、训练、推理配置
scripts/           开发、AutoDL、Docker、离线运行脚本
tests/             模型形状和金字塔测试
weights/           权重目录，默认放 aquasage_best.pt
docs/              方法文档和框图
```

## 本地开发

当前 WSL1 环境可能缺少 Node、Docker、Torch 和 FastAPI。具备依赖后可按以下方式运行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

前端开发：

```bash
cd frontend
npm install
npm run dev
```

前端开发服务默认代理到 `http://localhost:8000`。生产环境由 Docker 构建前端并让 FastAPI 托管 `frontend/dist`。

## Docker 在线构建与运行

```bash
docker build -t aquasage-uie:latest .
bash scripts/run_linux.sh
```

Windows：

```bat
scripts\run_windows.bat
```

服务启动后访问：

```text
http://localhost:8000
```

## 无网络离线部署

在有网络、有 Docker 的机器上：

```bash
bash scripts/build_offline_bundle.sh
```

生成 `offline_bundle/`，其中包含：

- `aquasage-uie.tar`：Docker 镜像；
- `weights/`：权重目录；
- `scripts/run_linux.sh` 与 `scripts/run_windows.bat`；
- `README.md` 与方法文档。

将 `offline_bundle/` 复制到离线机器或刻录到光盘。离线 Linux/WSL 运行：

```bash
cd offline_bundle
bash RUN_LINUX.sh
```

离线 Windows 运行：

```bat
cd offline_bundle
scripts\run_windows.bat
```

注意：离线机器仍需提前安装 Docker Desktop 或 Docker Engine。权重文件可以后续放入 `weights/aquasage_best.pt`，无需重建镜像。

## AutoDL 云训练

推荐直接使用云端流水线脚本，避免消耗本地内存和算力：

```bash
cd /root/AquaSAGE
DOWNLOAD_UIEB=1 bash scripts/cloud_autodl_uie_pipeline.sh
```

这个脚本会在 AutoDL 上创建环境、安装 PyTorch/Mamba 训练依赖、下载并整理 UIEB、训练、评估，并把最优权重复制到 `weights/aquasage_best.pt`。

默认数据目录：

```text
/root/autodl-tmp/datasets/UIE
  train/input
  train/target
  val/input
  val/target
```

启动训练：

```bash
PROJECT_DIR=/root/AquaSAGE \
DATA_ROOT=/root/autodl-tmp/datasets/UIE \
RUN_DIR=/root/autodl-tmp/AquaSAGE-runs \
bash scripts/autodl_train.sh
```

训练输出：

```text
/root/autodl-tmp/AquaSAGE-runs/best.pt
/root/autodl-tmp/AquaSAGE-runs/last.pt
```

将 `best.pt` 复制为：

```text
weights/aquasage_best.pt
```

后端会自动加载该权重。

更完整的云训练、手动上传数据、EUVP/LSUI 接入方式见 [docs/云端训练说明.md](/home/sunflower/AquaSAGE/docs/云端训练说明.md)。

## 数据集建议

推荐训练顺序：

1. UIEB 预热：950 张真实水下图，其中 890 张有参考图。
2. EUVP 扩展：包含 paired 和 unpaired 的水下增强数据。
3. LSUI 扩展：5004 对大规模水下图像对。
4. 船体、缺陷、腐蚀等任务数据微调。

公开资料：

- UIEB: https://arxiv.org/abs/1901.05495
- EUVP: https://arxiv.org/abs/1903.09766
- LSUI: https://arxiv.org/abs/2111.11843

官方入口：

- UIEB 项目页提供 raw/reference/challenging set 的 Google Drive 和 Baidu 链接，并说明 890 对参考图与 60 张 challenging 图。
- EUVP 官方页提供 paired/unpaired 数据说明与 Google Drive 下载入口。
- LSUI 论文确认包含 5004 对图像；若下载入口不可直接访问，可手动上传到 AutoDL 数据盘后用 `scripts/prepare_manual_dataset.sh` 整理。

## 测试

安装训练依赖后：

```bash
python -m pytest tests
```

当前测试覆盖：

- VFE/模型输出 shape；
- saliency 范围；
- 奇数尺寸拉普拉斯金字塔融合；
- CPU 小图推理。

## 常见问题

**没有权重能不能运行？**  
可以。`auto` 模式会走传统增强兜底，适合演示、前后端联调和离线展示。

**SSM 默认用什么实现？**  
训练配置默认 `ssm_backend: mamba` 且 `require_mamba: true`，需要安装 `requirements-gpu.txt`。推理演示配置允许在没有 Mamba 扩展时降级，避免离线展示中断；正式训练和论文结果应使用 Mamba/selective SSM。

**Docker 镜像是否包含数据集？**  
不包含。数据集体积大且授权各异，训练脚本只规定目录结构。离线演示只需要镜像和权重。

**如何替换模型？**  
将训练得到的 checkpoint 放到 `weights/aquasage_best.pt`，重启服务即可。
