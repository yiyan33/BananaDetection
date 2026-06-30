# Copilot 使用说明（仓库专用）

下面的说明帮助 AI 编码助手快速在本仓库中完成任务 —— 关注可执行命令、关键文件、约定与常见陷阱。

1. 项目概览
- 这是一个基于 PyTorch 的图像分类小型项目，用于香蕉成熟度分类（4 类：`overripe`、`ripe`、`rotten`、`unripe`）。
- 主要脚本：`train.py`（训练并保存 `best_model.pth` 和 `class_indices.json`）、`evaluate.py`（加载 `best_model.pth` 在 `dataset/test` 上评估）。
- 数据组织遵循 `torchvision.datasets.ImageFolder` 约定：
  - `dataset/train/<class>/*`
  - `dataset/valid/<class>/*`
  - `dataset/test/<class>/*`

2. 快速运行命令（开发者可直接使用）
- 训练：`python train.py`（会在当前目录写出 `best_model.pth` 和 `class_indices.json`）
- 评估：`python evaluate.py`（依赖 `best_model.pth`；若无则提示先训练）

3. 重要实现细节（对自动改动/重构很关键）
- 模型：使用 `torchvision.models.resnet18`，最后一层被替换为 `nn.Linear(num_ftrs, len(class_names))`。
- 图片预处理：输入大小固定为 `224x224`，并使用 ImageNet 的标准归一化参数（均值 `[0.485,0.456,0.406]`，方差 `[0.229,0.224,0.225]`）。
- 类别映射：`train.py` 会把 `image_datasets['train'].class_to_idx` 写入 `class_indices.json`，后端或服务需要读取该文件以保证标签一致性。
- 数据加载器：`DataLoader(..., num_workers=0)`（注意：在 Windows/CI 环境中默认是 0；不要盲目改为高值，除非确认运行环境）。

4. 约定与常见陷阱
- `ImageFolder` 的类别索引按字母顺序排列：仓库中的注释指出映射顺序（例如 `overripe` -> 0 等）；任何新增类必须同步更新数据文件夹并重新生成 `class_indices.json`。
- 模型 checkpoint 文件名：`best_model.pth`（训练脚本保存此文件并在验证准确率提升时覆盖）。评估脚本期望此文件存在。
- 训练使用 `pretrained=True` 初始化 ResNet，评估脚本使用 `pretrained=False` 但随后加载 `best_model.pth`，因此不要删除或改变 `best_model.pth` 的结构（层名/形状需匹配）。
- 训练配置（学习率、epoch、batch）在 `train.py` 顶部常量中设置；快速改动可直接编辑脚本。

5. 需要人工确认的地方（不要自动假设）
- 外部依赖版本：项目未包含 `requirements.txt`；请在修改依赖或 CI 前询问首选 PyTorch/torchvision 版本（当前代码基于 PyTorch API 常规用法，但细节可能随版本有差异）。
- 是否需要 GPU：代码会自动使用 `cuda:0`（若可用），但在没有 GPU 的环境下会降为 CPU。对性能敏感的更改需确认目标运行环境。

6. 对 AI 助手的具体建议（可直接复制为 PR 模板或 commit message）
- 修改模型或数据处理时：
  - 更新/检查 `train.py` 中的 `model.fc` 定义与 `evaluate.py` 加载逻辑是否一致。
  - 若变更类别数量，确保同步更新并重新生成 `class_indices.json`。
- 增加新脚本或服务（如 app.py、API）：请在 README 或新文件头部注明依赖与期望输入/输出（例如：输入图片 `224x224`，输出标签索引需与 `class_indices.json` 一致）。

7. 参考文件
- 训练逻辑与超参：[train.py](train.py)
- 评估脚本：[evaluate.py](evaluate.py)
- 数据布局：`dataset/`（查看 `train/ valid/ test/` 子目录）

若需我把以上内容合并到已有的 `.github/copilot-instructions.md`（若仓库已有该文件），或根据你的偏好调整语气/细节，请告诉我你希望保留或补充的要点。
