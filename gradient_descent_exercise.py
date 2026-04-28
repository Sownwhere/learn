"""
梯度下降练习文件

你只需要补全:
    gradient_descent(...)

运行:
    python gradient_descent_exercise.py
"""

from typing import List, Tuple


def loss(w: float) -> float:
    """目标函数: J(w) = (w - 3)^2 + 2"""
    return (w - 3) ** 2 + 2


def grad(w: float) -> float:
    """J(w) 对 w 的导数: dJ/dw = 2(w - 3)"""
    return 2 * (w - 3)


def gradient_descent(
    w0: float,
    lr: float,
    steps: int,
) -> List[Tuple[int, float, float]]:
    """
    TODO: 在这里实现梯度下降。

    期望返回:
        history: List[(step, w, J(w))]
        - step 从 1 开始计数
        - 每次更新完 w 后，把 (step, w, loss(w)) 追加到 history
    """
    # 在这里写你的代码

    history = []
    w = w0 # 初始化 w
    for step in range(steps):
        w = w - lr * grad(w)
        history.append((step + 1, w, loss(w)))
    return history



def main() -> None:
    w0 = 0.0
    lr = 0.1
    steps = 40

    print("=== 梯度下降练习 ===")
    print(f"初始值: w0={w0}, 学习率: lr={lr}, 迭代次数: {steps}")
    print(f"初始损失 J(w0) = {loss(w0):.6f}")
    print("目标最优点: w*=3")
    print()

    try:
        history = gradient_descent(w0=w0, lr=lr, steps=steps)
    except NotImplementedError as e:
        print(e)
        return

    print("step |      w       |    J(w)")
    print("-" * 31)
    for step, w, j in history:
        print(f"{step:>4d} | {w:>10.6f} | {j:>8.6f}")

    if history:
        _, final_w, final_j = history[-1]
        print()
        print(f"最终: w={final_w:.6f}, J(w)={final_j:.6f}")
        print(f"与最优点距离: |w-3|={abs(final_w - 3):.6f}")


if __name__ == "__main__":
    main()
