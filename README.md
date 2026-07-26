# LeNet-5 实现手写数字识别

基于 PyTorch 实现的经典卷积神经网络 **LeNet-5**，在 MNIST 手写数字数据集上进行训练和测试。

## LeNet-5 架构

```
输入 (1×28×28)
   ↓ Conv 1: 6个5×5卷积核 → 6×28×28
   ↓ AvgPool 2×2          → 6×14×14
   ↓ Conv 2: 16个5×5卷积核 → 16×10×10
   ↓ AvgPool 2×2          → 16×5×5
   ↓ Flatten              → 400
   ↓ FC 1                 → 120
   ↓ FC 2                 → 84
   ↓ FC 3 (输出)           → 10
```

## 项目结构

```
lenet5-mnist-pytorch/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_train.ipynb      # 模型构建、训练、评估、保存、可视化
│   └── 02_test.ipynb       # 加载已训练模型，测试与推理
├── models/                  # 存放训练好的模型权重
├── images/                  # README 配图
└── utils/                   # 工具函数
```

## 环境要求

- Python >= 3.8
- PyTorch >= 2.0
- Jupyter Notebook / JupyterLab

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 训练模型

```bash
jupyter notebook notebooks/01_train.ipynb
```

按顺序运行所有 Cell，训练完成后模型保存在 `models/lenet5_mnist.pth`。

### 2. 测试模型

```bash
jupyter notebook notebooks/02_test.ipynb
```

加载已训练的模型，对测试集图片进行推理。

## 预期结果

- 测试集准确率: **> 98%**
- 训练时间: Mac CPU 约 3-5 分钟 / GPU 约 30 秒

## 参考

- Y. LeCun et al., "Gradient-Based Learning Applied to Document Recognition", 1998
- MNIST: http://yann.lecun.com/exdb/mnist/
