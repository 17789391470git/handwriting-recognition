"""
手写字符识别系统 v2.0
基于 KNN + EMNIST 的数字/字母识别，Tkinter GUI
优化：线程安全、错误处理、全局状态管理、性能改进
"""

import sys
import gzip
import threading
import time
import os
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import tkinter as tk
from tkinter import messagebox
from io import BytesIO
from matplotlib import pyplot as plt
from sklearn.neighbors import KNeighborsClassifier


# ============================================================
# 配置
# ============================================================
CONFIG = {
    'k_neighbors': 5,
    'sample_size': 300,        # 测试集采样数
    'train_sample_size': 50000, # 训练集采样数（KNN 全量太慢，降采样）
    'image_size': 28,
    'data_dir_digits': 'digits',
    'data_dir_letters': 'letters',
}


# ============================================================
# 全局状态管理
# ============================================================
class AppState:
    """集中管理全局状态，避免 NameError"""
    def __init__(self):
        self.knn_digits = None
        self.knn_letters = None
        self.test_digits_sample = None
        self.test_digits_labels = None
        self.pred_digits = None
        self.test_letters_sample = None
        self.test_letters_labels = None
        self.pred_letters = None
        self._lock = threading.Lock()

    def reset(self):
        with self._lock:
            self.__init__()


state = AppState()


# ============================================================
# GUI 输出重定向
# ============================================================
class TextRedirect:
    """线程安全的 Text widget 输出重定向"""
    def __init__(self, text_widget):
        self.text_widget = text_widget
        self._lock = threading.Lock()

    def write(self, text):
        with self._lock:
            try:
                self.text_widget.after(0, self._insert, text)
            except tk.TclError:
                pass  # widget 已销毁

    def _insert(self, text):
        try:
            self.text_widget.insert(tk.END, text)
            self.text_widget.see(tk.END)
        except tk.TclError:
            pass

    def flush(self):
        pass


# ============================================================
# 数据加载
# ============================================================
def load_data(filename):
    """加载 EMNIST 图像数据（gzip 格式）"""
    if not os.path.exists(filename):
        raise FileNotFoundError(f"数据文件不存在: {filename}")
    with gzip.open(filename, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
        data = data.reshape(-1, CONFIG['image_size'] * CONFIG['image_size'])
        return data / np.float32(255)


def load_labels(filename):
    """加载 EMNIST 标签数据（gzip 格式）"""
    if not os.path.exists(filename):
        raise FileNotFoundError(f"标签文件不存在: {filename}")
    with gzip.open(filename, 'rb') as f:
        return np.frombuffer(f.read(), np.uint8, offset=8)


def prepare_dataset(data_type):
    """
    加载并保存数据集到 npy 文件
    data_type: 'digits' 或 'letters'
    """
    prefix = 'emnist-' + data_type
    data_dir = CONFIG[f'data_dir_{data_type}']

    log(f"开始加载 {data_type} 数据集...")
    start = time.time()

    train_data = load_data(f'{prefix}-train-images-idx3-ubyte.gz')
    train_labels = load_labels(f'{prefix}-train-labels-idx1-ubyte.gz')
    test_data = load_data(f'{prefix}-test-images-idx3-ubyte.gz')
    test_labels = load_labels(f'{prefix}-test-labels-idx1-ubyte.gz')

    os.makedirs(data_dir, exist_ok=True)
    np.save(f'{data_dir}/train_data.npy', train_data)
    np.save(f'{data_dir}/train_labels.npy', train_labels)
    np.save(f'{data_dir}/test_data.npy', test_data)
    np.save(f'{data_dir}/test_labels.npy', test_labels)

    log(f"{data_type} 数据集加载完成，用时 {time.time() - start:.2f}s")
    log(f"  训练集: {train_data.shape[0]} 样本 | 测试集: {test_data.shape[0]} 样本")


def train_knn(data_type):
    """
    训练 KNN 分类器（带降采样，避免全量 KNN 预测过慢）
    """
    data_dir = CONFIG[f'data_dir_{data_type}']
    train_data = np.load(f'{data_dir}/train_data.npy')
    train_labels = np.load(f'{data_dir}/train_labels.npy')

    # 降采样：KNN 预测复杂度 O(n_train)，全量太慢
    n = len(train_data)
    max_samples = CONFIG['train_sample_size']
    if n > max_samples:
        log(f"训练集降采样: {n} → {max_samples}")
        indices = np.random.choice(n, max_samples, replace=False)
        train_data = train_data[indices]
        train_labels = train_labels[indices]

    log(f"开始训练 {data_type} KNN (k={CONFIG['k_neighbors']})...")
    start = time.time()

    knn = KNeighborsClassifier(n_neighbors=CONFIG['k_neighbors'], n_jobs=-1)
    knn.fit(train_data, train_labels)

    elapsed = time.time() - start
    log(f"{data_type} 分类器训练完成，用时 {elapsed:.2f}s")

    with state._lock:
        if data_type == 'digits':
            state.knn_digits = knn
        else:
            state.knn_letters = knn

    return knn


def predict(data_type):
    """从测试集采样并预测"""
    data_dir = CONFIG[f'data_dir_{data_type}']
    test_data = np.load(f'{data_dir}/test_data.npy')
    test_labels = np.load(f'{data_dir}/test_labels.npy')

    # 确定可用样本数
    n_samples = min(CONFIG['sample_size'], len(test_data))
    log(f"从 {data_type} 测试集随机选取 {n_samples} 个样本...")

    indices = np.random.choice(len(test_data), n_samples, replace=False)
    sample_data = test_data[indices]
    sample_labels = test_labels[indices]

    # 获取分类器
    knn = state.knn_digits if data_type == 'digits' else state.knn_letters
    if knn is None:
        log(f"错误: 请先训练 {data_type} 分类器!")
        return

    log(f"开始预测...")
    start = time.time()
    pred_labels = knn.predict(sample_data)
    elapsed = time.time() - start
    log(f"预测完成，用时 {elapsed:.2f}s")

    accuracy = np.mean(pred_labels == sample_labels)
    log(f"{data_type} 识别准确率: {accuracy * 100:.2f}%")

    with state._lock:
        if data_type == 'digits':
            state.test_digits_sample = sample_data
            state.test_digits_labels = sample_labels
            state.pred_digits = pred_labels
        else:
            state.test_letters_sample = sample_data
            state.test_letters_labels = sample_labels
            state.pred_letters = pred_labels


def visualize(data_type):
    """可视化预测结果（前 8 个样本）"""
    if data_type == 'digits':
        sample = state.test_digits_sample
        true_labels = state.test_digits_labels
        pred_labels = state.pred_digits
    else:
        sample = state.test_letters_sample
        true_labels = state.test_letters_labels
        pred_labels = state.pred_letters

    if sample is None:
        log(f"错误: 请先执行 {data_type} 预测!")
        return

    n_show = min(8, len(sample))
    cols = 4
    rows = (n_show + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    if rows == 1:
        axes = [axes]
    axes_flat = [ax for row in axes for ax in row]

    for i in range(n_show):
        ax = axes_flat[i]
        ax.imshow(sample[i].reshape(CONFIG['image_size'], CONFIG['image_size']), cmap='gray')
        ax.set_xticks([])
        ax.set_yticks([])

        t = true_labels[i]
        p = pred_labels[i]
        if data_type == 'letters':
            t = chr(t + 96)
            p = chr(p + 96)

        color = 'green' if true_labels[i] == pred_labels[i] else 'red'
        ax.set_title(f"true: {t}  pred: {p}", fontsize=11, color=color)

    # 隐藏多余子图
    for i in range(n_show, len(axes_flat)):
        axes_flat[i].set_visible(False)

    plt.tight_layout()
    plt.show()
    log(f"{data_type} 可视化完成")


# ============================================================
# GUI 日志
# ============================================================
_log_widget = None

def log(text):
    """线程安全的日志输出"""
    print(text)  # 同时输出到 stdout
    if _log_widget:
        try:
            _log_widget.after(0, lambda: _log_widget.insert(tk.END, text + '\n'))
            _log_widget.after(0, lambda: _log_widget.see(tk.END))
        except tk.TclError:
            pass


# ============================================================
# 线程包装器（防止 GUI 阻塞）
# ============================================================
def run_in_thread(func, *args):
    """在后台线程执行函数，防止 GUI 卡死"""
    def wrapper():
        try:
            func(*args)
        except FileNotFoundError as e:
            log(f"文件错误: {e}")
            messagebox.showerror("文件错误", str(e))
        except Exception as e:
            log(f"执行错误: {e}")
            messagebox.showerror("错误", str(e))
    t = threading.Thread(target=wrapper, daemon=True)
    t.start()


# ============================================================
# GUI
# ============================================================
def create_gui():
    global _log_widget

    window = tk.Tk()
    window.title("手写字符识别系统 v2.0")
    window.geometry("650x520")
    window.configure(bg="#F0F4F8")
    window.resizable(True, True)

    # ---- 标题 ----
    title = tk.Label(window, text="手写字符识别系统", font=("微软雅黑", 16, "bold"),
                     bg="#F0F4F8", fg="#1a1a2e")
    title.pack(pady=(15, 5))

    subtitle = tk.Label(window, text="KNN + EMNIST | 数字 & 字母识别",
                        font=("微软雅黑", 10), bg="#F0F4F8", fg="#666")
    subtitle.pack(pady=(0, 10))

    # ---- 主体区域 ----
    main_frame = tk.Frame(window, bg="#F0F4F8")
    main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)

    # ---- 左侧按钮区 ----
    btn_frame = tk.LabelFrame(main_frame, text="操作", font=("微软雅黑", 10, "bold"),
                              bg="#F0F4F8", padx=10, pady=8)
    btn_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

    buttons = [
        ("加载数字数据集", lambda: run_in_thread(prepare_dataset, 'digits')),
        ("加载字母数据集", lambda: run_in_thread(prepare_dataset, 'letters')),
        ("训练数字分类器", lambda: run_in_thread(train_knn, 'digits')),
        ("训练字母分类器", lambda: run_in_thread(train_knn, 'letters')),
        ("数字预测", lambda: run_in_thread(predict, 'digits')),
        ("字母预测", lambda: run_in_thread(predict, 'letters')),
        ("数字可视化", lambda: run_in_thread(visualize, 'digits')),
        ("字母可视化", lambda: run_in_thread(visualize, 'letters')),
    ]

    for text, cmd in buttons:
        btn = tk.Button(btn_frame, text=text, command=cmd, width=18,
                        font=("微软雅黑", 9), relief=tk.RAISED, cursor="hand2")
        btn.pack(pady=3)

    # 分隔线 + 退出
    tk.Frame(btn_frame, height=1, bg="#ccc").pack(fill=tk.X, pady=8)
    tk.Button(btn_frame, text="退出", command=window.destroy, width=18,
              font=("微软雅黑", 9), fg="red", cursor="hand2").pack(pady=3)

    # ---- 右侧日志区 ----
    log_frame = tk.LabelFrame(main_frame, text="运行日志", font=("微软雅黑", 10, "bold"),
                              bg="#F0F4F8", padx=5, pady=5)
    log_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    log_text = tk.Text(log_frame, font=("Consolas", 10), wrap=tk.WORD,
                       bg="#1e1e2e", fg="#cdd6f4", insertbackground="white")
    scrollbar = tk.Scrollbar(log_frame, command=log_text.yview)
    log_text.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    log_text.pack(fill=tk.BOTH, expand=True)

    _log_widget = log_text

    # 重定向 stdout
    sys.stdout = TextRedirect(log_text)

    window.mainloop()


# ============================================================
# 启动
# ============================================================
if __name__ == '__main__':
    create_gui()
