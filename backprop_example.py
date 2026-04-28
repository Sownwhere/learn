"""
反向传播练习模板

你只需要补全:
    backward(cache, y_true)

运行:
    python backprop_example.py
"""

import math
from typing import Dict


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def bce_loss(y_hat: float, y_true: float, eps: float = 1e-12) -> float:
    """Binary cross-entropy for a single sample."""
    y_hat = min(max(y_hat, eps), 1.0 - eps)
    return -(y_true * math.log(y_hat) + (1.0 - y_true) * math.log(1.0 - y_hat))



def forward(x1: float, x2: float, params: Dict[str, float]) -> Dict[str, float]:
    """
    结构:
        input(2) -> hidden(2, sigmoid) -> output(1, sigmoid)
    """
    z1 = params["w11"] * x1 + params["w21"] * x2 + params["b1"]
    z2 = params["w12"] * x1 + params["w22"] * x2 + params["b2"]
    h1 = sigmoid(z1)
    h2 = sigmoid(z2)

    zo = params["v1"] * h1 + params["v2"] * h2 + params["c"]
    y_hat = sigmoid(zo)

    return {
        "v1": params["v1"],
        "v2": params["v2"],
        "x1": x1,
        "x2": x2,
        "z1": z1,
        "z2": z2,
        "h1": h1,
        "h2": h2,
        "zo": zo,
        "y_hat": y_hat,
    }


def backward(cache: Dict[str, float], y_true: float) -> Dict[str, float]:
    """
    TODO: 请在这里实现反向传播，返回每个参数的梯度:
        dw11, dw21, db1, dw12, dw22, db2, dv1, dv2, dc

    提示:
        1) 输出层 delta:
           dL/dzo = y_hat - y_true
        2) sigmoid 导数:
           sigma'(z) = sigma(z) * (1 - sigma(z))
        3) 链式法则逐层传递
    """
    # 在这里写你的代码

    delta_o = cache['y_hat'] - y_true # 输出层误差
    dv1 = delta_o * cache['h1']
    dv2 = delta_o * cache['h2']
    dc = delta_o


    # 隐藏层误差
    delta_1 = delta_o * cache["v1"] * cache['h1'] * (1 - cache['h1'])
    delta_2 = delta_o * cache["v2"] * cache['h2'] * (1 - cache['h2'])

    # input -> hidden
    dw11 = delta_1 * cache['x1']
    dw21 = delta_1 * cache['x2']
    db1 = delta_1
    dw12 = delta_2 * cache['x1']
    dw22 = delta_2 * cache['x2']
    db2 = delta_2

    return {
        "dw11": dw11,
        "dw21": dw21,
        "db1": db1,
        "dw12": dw12,
        "dw22": dw22,
        "db2": db2,
        "dv1": dv1,
        "dv2": dv2,
        "dc": dc,
    }

def sgd_step(params: Dict[str, float], grads: Dict[str, float], lr: float) -> None:
    params["w11"] -= lr * grads["dw11"]
    params["w21"] -= lr * grads["dw21"]
    params["b1"] -= lr * grads["db1"]

    params["w12"] -= lr * grads["dw12"]
    params["w22"] -= lr * grads["dw22"]
    params["b2"] -= lr * grads["db2"]

    params["v1"] -= lr * grads["dv1"]
    params["v2"] -= lr * grads["dv2"]
    params["c"] -= lr * grads["dc"]


def print_params(params: Dict[str, float]) -> None:
    keys = ["w11", "w21", "b1", "w12", "w22", "b2", "v1", "v2", "c"]
    print(", ".join(f"{k}={params[k]:+.6f}" for k in keys))


def main() -> None:
    # 单样本
    x1, x2 = 1.0, 0.5
    y_true = 1.0
    lr = 0.1

    # 初始化参数
    params = {
        "w11": 0.1,
        "w21": 0.2,
        "b1": 0.0,
        "w12": -0.1,
        "w22": 0.1,
        "b2": 0.0,
        "v1": 0.1,
        "v2": -0.3,
        "c": 0.0,
    }

    print("=== Backprop 练习 ===")
    print("初始参数:")
    print_params(params)
    print()

    cache_before = forward(x1, x2, params)
    loss_before = bce_loss(cache_before["y_hat"], y_true)
    print(f"更新前: y_hat={cache_before['y_hat']:.6f}, loss={loss_before:.6f}")

    try:
        grads = backward(cache_before, y_true)
    except NotImplementedError as e:
        print(e)
        return

    sgd_step(params, grads, lr=lr)

    cache_after = forward(x1, x2, params)
    loss_after = bce_loss(cache_after["y_hat"], y_true)

    print("\n更新后参数:")
    print_params(params)
    print(f"\n更新后: y_hat={cache_after['y_hat']:.6f}, loss={loss_after:.6f}")

    if loss_after < loss_before:
        print("很好，loss 下降了。")
    else:
        print("注意：loss 没有下降，请检查 backward() 梯度符号和链式法则。")


if __name__ == "__main__":
    main()
