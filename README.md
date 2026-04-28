# 学习练习题（梯度下降 + 反向传播）

这个目录里有两个练习文件：

- `gradient_descent_exercise.py`
- `backprop_example.py`

## 题目一：梯度下降（Gradient Descent）

目标函数：

\[
J(w) = (w - 3)^2 + 2
\]

已知：

- 初始值：`w0 = 0`
- 学习率：`lr = 0.1`
- 迭代次数：可先用 `10`

请完成：

1. 在 `gradient_descent_exercise.py` 中补全 `gradient_descent(...)`。
2. 每一步按公式更新参数：
   \[
   w \leftarrow w - lr \cdot \frac{dJ}{dw}, \quad \frac{dJ}{dw}=2(w-3)
   \]
3. 返回并打印每一步的 `(step, w, J(w))`。
4. 观察 `w` 是否逐步接近最优点 `w*=3`，并观察损失是否下降。

运行：

```bash
python gradient_descent_exercise.py
```

---

## 题目二：反向传播（Backpropagation）

网络结构（单样本）：

- 输入层：`x1=1.0, x2=0.5`
- 隐藏层：2 个神经元，激活函数 sigmoid
- 输出层：1 个神经元，激活函数 sigmoid
- 标签：`y_true = 1.0`
- 损失：二分类交叉熵（BCE）

初始参数：

- 输入 -> 隐藏：
  - `w11=0.1, w21=0.2, b1=0.0`
  - `w12=-0.1, w22=0.1, b2=0.0`
- 隐藏 -> 输出：
  - `v1=0.1, v2=-0.3, c=0.0`

请完成：

1. 在 `backprop_example.py` 中补全 `backward(cache, y_true)`。
2. 返回以下梯度：
   - `dw11, dw21, db1, dw12, dw22, db2, dv1, dv2, dc`
3. 使用链式法则从输出层往回推导。

提示：

- 输出层：
  \[
  \delta_o = \frac{dL}{d z_o} = y\_hat - y\_true
  \]
- sigmoid 导数：
  \[
  \sigma'(z)=\sigma(z)(1-\sigma(z))
  \]

运行：

```bash
python backprop_example.py
```
