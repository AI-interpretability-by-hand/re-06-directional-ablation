# Directional ablation · 定向消融

**AI-interpretability-by-hand · Chapter 08 · 投影后，信息去了哪里？**

三个档案记录，两个坐标，两条看似相同的判断规则。我们将先用纸笔预测投影结果，再让 NumPy 逐行核对。

Three archive records, two coordinates and two rules that agree on all three observations. Predict the projection by hand, then verify each row with NumPy.

[双语跟写课 · Coding session](https://ai-interpretability-by-hand.chris02.chatgpt.site/#08-code) · [Git bundle · 七个教学版本](https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/08.bundle)

本仓库的 main 提供可直接运行的参考解。跟写课使用包含七个标签的 Git 历史。在一个新目录中运行以下命令打开完整练习。

The main branch contains the runnable solution. For the video, clone the seven-checkpoint course bundle in a fresh directory. You can compare the buggy and corrected implementations with Git.

```bash
curl -fL https://ai-interpretability-by-hand.chris02.chatgpt.site/labs/08.bundle -o 08.bundle
git clone 08.bundle archive-lab
cd archive-lab
git tag --list
```

## start · 建立环境 · Set up

在仓库根目录中运行下列命令。`uv` 会选取 Python 3.12，并按 `uv.lock` 安装 NumPy 和 pytest。

Run the following commands at the repository root. [uv](https://docs.astral.sh/uv/getting-started/installation/) selects Python 3.12 and installs NumPy and pytest from `uv.lock`.

```bash
uv sync --locked
uv run python -c "import numpy, pytest; print(numpy.__version__, pytest.__version__)"
```

预期输出 / Expected output → `2.3.5 8.4.2`

每一节的标记都对应一次提交。在干净的工作区中，用 `git switch --detach 01-data` 打开第一步。练习时可用 `git switch -c my-work start` 建立自己的分支，在 `main` 查看完整答案。用 `git diff 01-data 02-direction -- ablation.py` 比较相邻步骤。

Each heading names a Git tag. In a clean working tree, open the first example with `git switch --detach 01-data`. Start your own branch with `git switch -c my-work start`. The complete answer lives on `main`. To compare two steps, try `git diff 01-data 02-direction -- ablation.py`.

## 01-data · 一行一张卡 · One card per row

```bash
uv run python ablation.py
```

`H.shape` 是 `(3, 2)`。两列分别标出封存与年份缺失。三行依次为齐全、封存、缺年。圈出后两行，先算均值。

`H.shape` is `(3, 2)`. The columns indicate a sealed file and a missing year. The rows represent a complete record, a sealed record and one with a missing year. Circle the last two rows and calculate their mean.

## 02-direction · 比较两个均值 · Compare the means

```bash
uv run python ablation.py
```

均值差 `[0.5, 0.5]` 指向对角线。单位化后，三行投影长度约为 `[0, 0.7071, 0.7071]`。后两个数相等，这会让下一步的实现错误悄悄通过。

The contrast `[0.5, 0.5]` points along the diagonal. After normalization the three signed lengths are approximately `[0, 0.7071, 0.7071]`. The equal lengths in the last pair will hide a bug in the next step.

## 03-projection · 广播实验 · The broadcasting experiment

这一版有一个可复现的广播错误。保持方向不变，依次执行三条命令，先试着预测每行的结果。

This checkpoint contains a reproducible broadcasting bug. Keep the direction fixed and predict each result before running the commands in order.

```bash
uv run python ablation.py pair
uv run python ablation.py mixed
uv run python ablation.py all
```

| Case | 输入 / Input | 观察 / Observation |
| --- | --- | --- |
| `pair` | 封存、缺年 / sealed, missing | 长度相同，碰巧通过 / Equal lengths hide the bug. `True` |
| `mixed` | 封存、齐全 / sealed, complete | 第二行应保持原点，却成了 `[-0.5, 0]` / The origin moves. `False` |
| `all` | 齐全、封存、缺年 / all three cards | `(3,)` 与 `(2,)` 无法广播 / Incompatible shapes raise `ValueError`. |

用手指跟踪 `(H @ r) * r`。两行时，两个一维数组逐坐标相乘，结果只有两个数。减法会把这同一个向量从每行都减去。混合样本里第一张的长度乘进第一列，第二张的长度乘进第二列。

Trace `(H @ r) * r` by hand. With two rows, the one-dimensional arrays multiply coordinate by coordinate. Subtraction then uses the same two numbers for every row. In the mixed pair, the first card's length controls column one and the second card's length controls column two.

## 04-fix-broadcasting · 让长度变成一列 · Make the lengths a column

```bash
uv run python ablation.py pair
uv run python ablation.py mixed
uv run python ablation.py all
```

`[:, None]` 把 `(n,)` 变成 `(n, 1)`。乘以形状为 `(2,)` 的方向后，得到 `(n, 2)`。三次检查均返回 `True`，齐全卡保留在原点。

`[:, None]` reshapes `(n,)` into `(n, 1)`. Multiplication by the direction of shape `(2,)` produces `(n, 2)`. All three checks now return `True` and the complete card stays at the origin.

## 05-tests · 固定五项检查 · Five regression tests

```bash
uv run pytest
```

逐项检查单位方向、零均值差、混合批次、正交性和幂等性。预期输出 `5 passed`。用 `git diff 03-projection 04-fix-broadcasting -- ablation.py` 找到修复广播的那一行。

Check the unit direction, coincident means, a mixed batch, orthogonality and idempotence. Expect `5 passed`. Run `git diff 03-projection 04-fix-broadcasting -- ablation.py` to isolate the broadcasting fix.

**练习 / Exercise.** 在纸上分别计算 `x + y - 0.5` 和 `(x - y)**2 - 0.5`。三张原始卡片和三张投影卡片中，哪些会使两种得分发生分歧？

Compute `x + y - 0.5` and `(x - y)**2 - 0.5` for the three original cards and their projections. Where do the scores disagree?

## solution · 两个读出与学习记录 · Two readouts and a progress record

```bash
uv run python ablation.py
uv run python check.py
```

`solve` 分别计算两条规则，正分代表弃答。`check.py` 调用 pytest，在项目根目录写入 `progress.json`。将这个文件导入第 08 章的学习进度。修正代码后重新运行，文件里的通过数会随本次测试结果更新。

`solve` computes both rules. Positive scores mean abstention. `check.py` runs pytest and writes `progress.json` at the project root. Import this file into the Chapter 08 progress panel. A new run updates the count after you edit the code.

| Card / 卡片 | Before A, B / 原始 | After A / 投影后 A | After B / 投影后 B |
| --- | ---: | ---: | ---: |
| Complete / 齐全 | −0.5 | −0.5 | −0.5 |
| Sealed / 封存 | 0.5 | −0.5 | 0.5 |
| Missing / 缺年 | 0.5 | −0.5 | 0.5 |

投影消除了坐标和，保持了坐标差。A 改变两次，B 保持不变。试试看，若再来一张同时封存和缺年的卡，投影前两条规则还会一致吗？

Projection removes the coordinate sum and preserves the difference. Rule A flips twice. Rule B keeps its original scores. Try a fourth card with both flags set. Do the rules still agree before projection?

六项通过时的记录 / Record after all six tests pass

```json
{"session": "08", "passed": 6, "total": 6}
```
