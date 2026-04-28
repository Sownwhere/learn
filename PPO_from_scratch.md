# 从 0 搭建 PPO 算法

这份文档的目标不是直接背代码，而是让你知道 PPO 每一步在做什么、为什么要这么做、代码应该怎么拆。

建议学习顺序：

1. 先理解强化学习里的数据长什么样。
2. 再理解 Actor-Critic。
3. 然后实现采样、优势估计、PPO 损失。
4. 最后把训练循环跑起来，并学会检查是否训练正常。

---

## 0. PPO 要解决什么问题

强化学习的目标是让智能体在环境中不断试错，学到一个策略：

\[
\pi_\theta(a|s)
\]

意思是：在状态 `s` 下，用参数为 `theta` 的策略，选择动作 `a` 的概率。

PPO，全称 Proximal Policy Optimization，核心思想是：

> 每次更新策略时，不要让新策略和旧策略差太远。

如果更新太猛，策略可能突然变坏，训练会崩。PPO 用一个裁剪目标函数限制更新幅度。

---

## 1. 你需要先记住的符号

| 符号 | 含义 |
| --- | --- |
| `s_t` | 第 `t` 步状态 |
| `a_t` | 第 `t` 步动作 |
| `r_t` | 第 `t` 步奖励 |
| `done_t` | episode 是否结束 |
| `V(s_t)` | critic 对状态价值的估计 |
| `log_prob(a_t)` | actor 选择动作 `a_t` 的对数概率 |
| `A_t` | advantage，表示这个动作比平均水平好多少 |
| `R_t` | return，目标价值 |

PPO 训练时最重要的数据不是单独的 `(s, a, r)`，而是一整段 rollout：

```text
states      = [s0, s1, s2, ...]
actions     = [a0, a1, a2, ...]
rewards     = [r0, r1, r2, ...]
dones       = [d0, d1, d2, ...]
log_probs   = [lp0, lp1, lp2, ...]
values      = [v0, v1, v2, ...]
```

---

## 2. Actor-Critic 是什么

PPO 通常使用 Actor-Critic 结构。

### Actor

Actor 负责输出动作分布：

\[
\pi_\theta(a|s)
\]

离散动作环境中，Actor 输出每个动作的 logits，然后用 categorical distribution 采样动作。

示例：

```python
logits = actor(state)
dist = torch.distributions.Categorical(logits=logits)
action = dist.sample()
log_prob = dist.log_prob(action)
```

### Critic

Critic 负责估计当前状态未来能拿到多少总奖励：

\[
V_\phi(s)
\]

示例：

```python
value = critic(state)
```

### 为什么两个都需要

Actor 告诉我们“怎么行动”。

Critic 告诉我们“这个状态大概值多少钱”。

如果某个动作拿到的结果比 Critic 预期更好，这个动作应该被鼓励；如果比预期更差，就应该被抑制。

---

## 3. 项目结构建议

可以新建一个 `ppo_from_scratch.py`，按下面结构写：

```text
ppo_from_scratch.py

1. import
2. 超参数
3. ActorCritic 网络
4. RolloutBuffer
5. 采样函数 collect_rollout
6. GAE 计算函数 compute_gae
7. PPO 更新函数 update
8. 主训练循环 train
```

先不要追求复杂封装。能跑、能看懂、能调试，比写得高级更重要。

---

## 4. 第一步：准备依赖

推荐先用经典控制环境，比如 `CartPole-v1`。

需要的库：

```bash
pip install torch gymnasium
```

代码开头：

```python
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
```

---

## 5. 第二步：设置超参数

```python
env_id = "CartPole-v1"

total_updates = 500
rollout_steps = 2048
update_epochs = 10
minibatch_size = 64

gamma = 0.99
gae_lambda = 0.95
clip_coef = 0.2
value_coef = 0.5
entropy_coef = 0.01
learning_rate = 3e-4
max_grad_norm = 0.5
```

这些参数含义：

| 参数 | 作用 |
| --- | --- |
| `gamma` | 未来奖励折扣率 |
| `gae_lambda` | GAE 平滑系数 |
| `clip_coef` | PPO 裁剪范围，常用 `0.1` 到 `0.3` |
| `value_coef` | critic loss 权重 |
| `entropy_coef` | 鼓励探索的权重 |
| `update_epochs` | 同一批 rollout 数据重复训练几轮 |
| `max_grad_norm` | 梯度裁剪，防止更新过大 |

---

## 6. 第三步：写 ActorCritic 网络

CartPole 的状态是 4 维连续向量，动作是 2 个离散动作。

```python
class ActorCritic(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )

        self.actor = nn.Linear(64, action_dim)
        self.critic = nn.Linear(64, 1)

    def get_value(self, obs):
        hidden = self.shared(obs)
        return self.critic(hidden).squeeze(-1)

    def get_action_and_value(self, obs, action=None):
        hidden = self.shared(obs)
        logits = self.actor(hidden)
        dist = Categorical(logits=logits)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        value = self.critic(hidden).squeeze(-1)

        return action, log_prob, entropy, value
```

学习重点：

1. `actor` 不直接输出动作，而是输出动作分布。
2. `log_prob` 后面要用于 PPO ratio。
3. `entropy` 用来鼓励探索。
4. `critic` 输出一个标量价值。

---

## 7. 第四步：写 RolloutBuffer

PPO 是 on-policy 算法。意思是：当前策略采样的数据，只适合当前这一轮更新，用完就丢。

你需要保存这些内容：

```python
class RolloutBuffer:
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []

    def add(self, state, action, reward, done, log_prob, value):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)

    def clear(self):
        self.__init__()
```

注意：保存的是旧策略产生的 `log_prob`。PPO 更新时会比较：

```text
新策略 log_prob
旧策略 log_prob
```

---

## 8. 第五步：采样 rollout

采样过程就是让当前策略和环境交互。

伪代码：

```text
for step in rollout_steps:
    用 actor 根据 state 采样 action
    保存 log_prob 和 value
    env.step(action)
    存 state, action, reward, done, log_prob, value
    如果 done，reset 环境
```

代码示例：

```python
def collect_rollout(env, model, buffer, state, rollout_steps, device):
    episode_rewards = []
    current_ep_reward = 0.0

    for _ in range(rollout_steps):
        state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)

        with torch.no_grad():
            action, log_prob, _, value = model.get_action_and_value(state_tensor)

        next_state, reward, terminated, truncated, _ = env.step(action.item())
        done = terminated or truncated

        buffer.add(
            state,
            action.item(),
            reward,
            done,
            log_prob.item(),
            value.item(),
        )

        current_ep_reward += reward
        state = next_state

        if done:
            episode_rewards.append(current_ep_reward)
            current_ep_reward = 0.0
            state, _ = env.reset()

    return state, episode_rewards
```

检查点：

1. `state` 存的是执行动作前的状态。
2. `log_prob` 和 `value` 要用 `torch.no_grad()` 算，因为采样阶段不更新。
3. episode 结束后必须 reset。

---

## 9. 第六步：计算 Advantage 和 Return

PPO 的核心更新依赖 advantage：

\[
A_t = R_t - V(s_t)
\]

但实际中常用 GAE：

\[
\delta_t = r_t + \gamma V(s_{t+1})(1-done_t) - V(s_t)
\]

\[
A_t = \delta_t + \gamma \lambda (1-done_t) A_{t+1}
\]

然后：

\[
R_t = A_t + V(s_t)
\]

代码：

```python
def compute_gae(rewards, dones, values, next_value, gamma, gae_lambda):
    advantages = []
    gae = 0.0

    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_non_terminal = 1.0 - dones[t]
            next_v = next_value
        else:
            next_non_terminal = 1.0 - dones[t]
            next_v = values[t + 1]

        delta = rewards[t] + gamma * next_v * next_non_terminal - values[t]
        gae = delta + gamma * gae_lambda * next_non_terminal * gae
        advantages.insert(0, gae)

    advantages = torch.tensor(advantages, dtype=torch.float32)
    values = torch.tensor(values, dtype=torch.float32)
    returns = advantages + values

    return advantages, returns
```

检查点：

1. `done=True` 时，未来价值要断开。
2. `advantages` 通常要标准化：

```python
advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
```

---

## 10. 第七步：理解 PPO clipped loss

旧策略产生动作的概率：

\[
\pi_{\theta old}(a_t|s_t)
\]

新策略产生同一动作的概率：

\[
\pi_\theta(a_t|s_t)
\]

两者比值：

\[
r_t(\theta)=\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta old}(a_t|s_t)}
\]

代码里用 log probability 更稳定：

```python
ratio = torch.exp(new_log_probs - old_log_probs)
```

PPO 的裁剪目标：

\[
L^{CLIP} = \min(r_t A_t, clip(r_t, 1-\epsilon, 1+\epsilon) A_t)
\]

代码：

```python
pg_loss1 = advantages * ratio
pg_loss2 = advantages * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
policy_loss = -torch.min(pg_loss1, pg_loss2).mean()
```

为什么前面有负号：

PyTorch 优化器默认最小化 loss，但策略梯度目标是最大化收益，所以取负号。

---

## 11. 第八步：写 PPO update

更新时需要把 buffer 转成 tensor：

```python
states = torch.tensor(buffer.states, dtype=torch.float32, device=device)
actions = torch.tensor(buffer.actions, dtype=torch.long, device=device)
old_log_probs = torch.tensor(buffer.log_probs, dtype=torch.float32, device=device)
values = buffer.values
rewards = buffer.rewards
dones = buffer.dones
```

完整更新函数：

```python
def update(model, optimizer, buffer, next_value, device):
    states = torch.tensor(buffer.states, dtype=torch.float32, device=device)
    actions = torch.tensor(buffer.actions, dtype=torch.long, device=device)
    old_log_probs = torch.tensor(buffer.log_probs, dtype=torch.float32, device=device)

    advantages, returns = compute_gae(
        buffer.rewards,
        buffer.dones,
        buffer.values,
        next_value,
        gamma,
        gae_lambda,
    )

    advantages = advantages.to(device)
    returns = returns.to(device)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    batch_size = states.shape[0]
    indices = torch.arange(batch_size, device=device)

    for _ in range(update_epochs):
        shuffled_indices = indices[torch.randperm(batch_size, device=device)]

        for start in range(0, batch_size, minibatch_size):
            mb_idx = shuffled_indices[start:start + minibatch_size]

            _, new_log_probs, entropy, new_values = model.get_action_and_value(
                states[mb_idx],
                actions[mb_idx],
            )

            ratio = torch.exp(new_log_probs - old_log_probs[mb_idx])

            mb_advantages = advantages[mb_idx]
            pg_loss1 = mb_advantages * ratio
            pg_loss2 = mb_advantages * torch.clamp(
                ratio,
                1 - clip_coef,
                1 + clip_coef,
            )
            policy_loss = -torch.min(pg_loss1, pg_loss2).mean()

            value_loss = ((new_values - returns[mb_idx]) ** 2).mean()
            entropy_loss = entropy.mean()

            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
```

检查点：

1. `old_log_probs` 必须来自采样阶段，不能重新算。
2. `new_log_probs` 来自当前正在更新的 model。
3. `ratio` 如果经常远离 `1.0`，说明更新太猛。
4. `entropy` 越大，策略越随机；训练后期通常会下降。

---

## 12. 第九步：主训练循环

```python
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = gym.make(env_id)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    model = ActorCritic(obs_dim, action_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    buffer = RolloutBuffer()

    state, _ = env.reset()

    for update_idx in range(1, total_updates + 1):
        buffer.clear()

        state, episode_rewards = collect_rollout(
            env,
            model,
            buffer,
            state,
            rollout_steps,
            device,
        )

        state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            next_value = model.get_value(state_tensor).item()

        update(model, optimizer, buffer, next_value, device)

        if episode_rewards:
            avg_reward = sum(episode_rewards) / len(episode_rewards)
            print(f"update={update_idx}, avg_reward={avg_reward:.2f}")

    env.close()


if __name__ == "__main__":
    train()
```

运行：

```bash
python ppo_from_scratch.py
```

CartPole 如果训练正常，平均奖励会逐渐接近 `500`。

---

## 13. 最小完整代码拼装顺序

不要一次性全写完。建议按这个顺序验证：

1. 写 `ActorCritic`，输入一个随机 state，确认能输出 `action/log_prob/value`。
2. 写 `RolloutBuffer`，手动 add 几条数据，确认长度正确。
3. 写 `collect_rollout`，先采样 `128` 步，确认环境能跑。
4. 写 `compute_gae`，确认输出长度等于 rollout 长度。
5. 写 `update`，确认 loss 能 backward。
6. 写 `train`，观察 reward 是否上升。

每一步都能单独测试，出错时更容易定位。

---

## 14. 常见错误和排查方法

### reward 完全不上升

优先检查：

1. `old_log_probs` 是否是在采样时保存的。
2. `action` 的 dtype 是否是 `torch.long`。
3. `done=True` 后是否 reset 环境。
4. advantage 是否标准化。
5. learning rate 是否过大。

### loss 是 NaN

优先检查：

1. reward 是否异常大。
2. advantage 标准化时是否加了 `1e-8`。
3. logits 是否爆炸。
4. 是否做了梯度裁剪。

### 策略很快不探索

可能是 `entropy_coef` 太小。可以试：

```python
entropy_coef = 0.02
```

### ratio 变化太大

可能是学习率过大或 update epoch 太多。可以试：

```python
learning_rate = 1e-4
update_epochs = 4
```

---

## 15. 你应该打印哪些指标

训练时建议打印：

```text
avg_reward
policy_loss
value_loss
entropy
ratio_mean
approx_kl
```

`approx_kl` 可以这样估计：

```python
approx_kl = (old_log_probs[mb_idx] - new_log_probs).mean()
```

大致判断：

| 指标 | 正常现象 |
| --- | --- |
| `avg_reward` | 总体上升，允许波动 |
| `entropy` | 前期较高，后期下降 |
| `value_loss` | 可能波动，不一定单调下降 |
| `ratio_mean` | 通常接近 `1.0` |
| `approx_kl` | 不应长期很大 |

---

## 16. PPO 的完整心智模型

可以把 PPO 理解成下面这条流水线：

```text
当前策略
  ↓
和环境交互，收集 rollout
  ↓
critic 估计每个状态的价值
  ↓
用 GAE 算 advantage
  ↓
比较新旧策略对同一动作的概率
  ↓
用 clipped loss 限制策略更新幅度
  ↓
同时训练 actor 和 critic
  ↓
丢掉旧数据，重新采样
```

最关键的三句话：

1. PPO 是 on-policy，旧数据不能反复长期使用。
2. PPO 更新时比较的是“新策略”和“采样时的旧策略”。
3. clipped loss 的作用是防止策略一次改得太多。

---

## 17. 练习任务

完成下面练习，基本就能真正掌握 PPO。

### 练习一：跑通 CartPole

目标：

```text
avg_reward > 450
```

要求：

1. 实现 `ppo_from_scratch.py`。
2. 每 10 个 update 打印平均 reward。
3. 记录成功时的超参数。

### 练习二：增加日志

给 `update` 返回这些值：

```python
{
    "policy_loss": policy_loss.item(),
    "value_loss": value_loss.item(),
    "entropy": entropy_loss.item(),
    "ratio_mean": ratio.mean().item(),
}
```

训练时打印它们，观察每个指标如何变化。

### 练习三：调整超参数

分别尝试：

```python
clip_coef = 0.1
clip_coef = 0.3
learning_rate = 1e-4
learning_rate = 1e-3
entropy_coef = 0.0
entropy_coef = 0.02
```

记录：

1. 哪组训练最快。
2. 哪组最稳定。
3. 哪组最容易失败。

### 练习四：换环境

把环境换成：

```python
env_id = "Acrobot-v1"
```

观察：

1. reward 范围是否不同。
2. 原超参数是否还能用。
3. 是否需要更长训练。

---

## 18. 下一步

学完这份文档后，可以继续补三个方向：

1. 用 vectorized environments 并行采样，提高速度。
2. 支持连续动作环境，用 `Normal` 分布替代 `Categorical`。
3. 加入 KL early stopping，让 PPO 更稳定。

只要你能清楚说出 `log_prob`、`advantage`、`ratio`、`clip` 各自的作用，就已经掌握 PPO 的核心了。
