# 手写字符识别系统

基于 KNN + EMNIST 的手写数字/字母识别系统，Python + Tkinter GUI。

## 功能

- 数字（0-9）和字母（A-Z）识别
- EMNIST 数据集自动加载与预处理
- KNN 分类器训练与批量预测
- 预测结果可视化（真实 vs 预测标签）
- 多线程 GUI，不卡顿

## 运行

```bash
pip install numpy scikit-learn matplotlib
python 手写字符识别系统_optimized.py
```

## 数据集

使用 [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) 数据集，
需提前下载以下文件放到项目根目录：

- `emnist-digits-train-images-idx3-ubyte.gz`
- `emnist-digits-train-labels-idx1-ubyte.gz`
- `emnist-digits-test-images-idx3-ubyte.gz`
- `emnist-digits-test-labels-idx1-ubyte.gz`
- `emnist-letters-train-images-idx3-ubyte.gz`
- `emnist-letters-train-labels-idx1-ubyte.gz`
- `emnist-letters-test-images-idx3-ubyte.gz`
- `emnist-letters-test-labels-idx1-ubyte.gz`

## 技术栈

- Python 3
- scikit-learn（KNN 分类器）
- NumPy（数据处理）
- Matplotlib（可视化）
- Tkinter（GUI）
