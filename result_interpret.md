
## First, Distinguish Between the Two Probabilities

For each slot value heard by the assistant, there are two probabilities of "this value was misheard":

* **p_hat**: Output by the logistic regression model you trained, taking features such as Whisper's word-level confidence and consistency across multiple samples as inputs.
* **p_llm**: Obtained by directly asking Llama, "What do you think the probability is that this value was misheard?"

Every value has ground truth afterward, so we know whether it was actually wrong or not (`y=1` means wrong, `y=0` means right). "Well-calibrated" means that among the values where `p_hat` predicts a 30% chance of error, the actual error rate is also close to 30%.

## 1. Reliability Diagrams `reliability_*.png` (RQ2, RQ4)

I just opened the two plots for `music_5`:

**The `p_hat` plot:**

* In the top panel, the x-axis is the predicted `p_hat` and the y-axis is the actual error rate in that bin. The gray dashed line represents perfect calibration.
* The blue line closely tracks the diagonal, meaning when it predicts 0.2, the true error rate is around 0.2. In the 0.6–0.9 range, the blue line dips slightly below the dashed line, indicating it slightly overestimates errors there.
* The histogram below shows the sample distribution: most values have `p_hat` near 0 (most values are indeed correct), with a smaller cluster around 0.7–0.9. It is able to separate out the "likely wrong" ones.

**The `p_llm` plot:**

* The blue line lies flat around 0–0.2. Even when Llama reports 0.8 or 1.0, only about 18% are actually wrong.
* The histogram shows it predicts 0.8 for the vast majority of values—essentially guessing indiscriminately and being severely pessimistic.

## 2. `estimate_error.csv`: Summarizing the Plots Above into Numbers (RQ2, RQ4)

| Column | Meaning | p_hat | p_llm |
| --- | --- | --- | --- |
| `ece` | Average distance of the blue line from the dashed line; **smaller is better** | ~0.03 | ~0.55 |
| `auroc` | Probability that a randomly drawn wrong value scores higher than a randomly drawn right value. 0.5 is random guessing, 1 is perfect; **larger is better** | ~0.90 | ~0.58 |
| `brier` | Mean squared error between predicted probabilities and 0/1 ground truth; smaller is better | ~0.07 | ~0.46 |
| `base_rate` | Proportion of values that are actually wrong | ~14–18% | Same as left |
| `ece_lo`/`ece_hi` | 95% confidence interval for ECE |  |  |

My statement that "`p_hat` is well-calibrated" is based on this table together with that plot: an ECE of 0.03 is very small, and an AUROC of 0.90 is very high.

**One caveat:** `n≈11000` rows comes from pooling logs across all 10 policies. The same utterance is counted multiple times across different policies, so the confidence intervals are artificially narrow. Before writing the report, it's best to recompute using only a single policy (e.g., `no_repair`).

## 3. `estimate_by_type.csv`: AUROC Broken Down by Error Type (RQ2, RQ4)

This answers which types of errors `p_hat` can detect. Substitution (misheard words) and insertion (extra words) are at 0.92–0.97, while extraction (Llama extraction errors) is only around 0.8. The reason makes sense: Whisper's confidence scores cannot see errors that happen during the extraction stage.

## 4. `mistake_types.csv`: Where Errors Occur (RQ1)

The proportion of each outcome type under each condition. For example, in `music_5`: 85% correct, 12.5% substitution (the majority), 3.7% extraction, and very few others. The takeaway is that the main source of error is mishearing words, rather than missing them.

## 5. `episode_summary.csv`: Full-Dialogue Performance (RQ3, Core)

Each row corresponds to a `(noise condition, policy)` pair. Focus on these columns:

* `task_success`: Proportion of dialogues where all slots are completely correct.
* `wrong_commit_rate`: Proportion of wrong values that get committed.
* `effort_s`: Extra seconds the user spends on repairs.
* Columns with `_lo`/`_hi` suffixes are confidence intervals.

RQ3 aims to show that U2R outperforms fixed policies in achieving "high success rate and low effort." Right now, `task_success` is only around 15% for all policies, so no meaningful difference can be seen. That's why I said last time that the pipeline needs to be fixed first.

## 6. `policy_tests.csv`: Significance Tests Comparing U2R Against Each Baseline (RQ3)

Each row represents U2R minus a baseline (the `vs` column):

* `diff`: Difference on the given `metric`. For `wrong_commit_rate`, negative values mean U2R is better.
* `p_holm`: p-value after Holm multiple-comparison correction.
* `reject=True`: Statistically significant difference.

Currently, U2R significantly outperforms `always_spell`, `always_type`, and `no_repair`, but shows no significant difference compared to `always_confirm` and `raw_conf_threshold`.

## 7. The Other Two CSVs

* `per_dialogue.csv`: Raw data with one row per dialogue; all the summaries above are computed from this file.
* `first_error_km.csv`: Survival curve data for "which turn the first error occurs," which can be plotted as a Kaplan–Meier curve. The `survival` column represents the proportion of dialogues that have not yet encountered an error by turn `t`.

## Summary as a Report Structure

* **RQ1**: `mistake_types`
* **RQ2**: `p_hat`'s `estimate_error`, `reliability` plots, and `estimate_by_type`
* **RQ3**: `episode_summary`, `policy_tests`, and `first_error_km`
* **RQ4**: The same set of metrics for `p_llm`, compared against `p_hat`

RQ2 and RQ4 can be written up right now, while RQ3 will have to wait until the pipeline is fixed and re-run.

Would you like me to write a quick script to recompute `p_hat`'s ECE and AUROC using just a single policy, and also plot `episode_summary` as a success-rate vs. effort scatter plot? That would make it much easier to see at a glance.


---


Each row is one noise condition. Each cell is the **fraction of heard slot values** in that condition that fell into that category, so every row sums to 1. The file is built in [evaluate.py:70](error_scripts/evaluate.py#L70) with `pd.crosstab(..., normalize="index")`. The labels come from `label_slot` in [align.py:113-152](error_scripts/align.py#L113-L152).

To assign a label, it compares three things:
- **ref_value**: the true value from the goal.
- **hyp_value**: the value Llama extracted.
- **Word alignment**: what the customer actually said versus Whisper's transcript, aligned word by word.

| Column | Meaning | Example |
|---|---|---|
| `condition` | Noise type and SNR in dB. `music_5` means background music at 5 dB, which is louder (worse) than 10 dB. | |
| `correct` | The extracted value matches the true value after normalization. | |
| `substitution` | At least one word of the slot was heard as a different word. | "Megan Chang" heard as "meghan chang"; "Stephens" heard as "stevens" |
| `deletion` | All or some of the slot's words were missing from the transcript, with no wrong words. | Email `jeremyrivers48@yahoo.com` came out as just `yahoo.com` |
| `insertion` | The system filled a slot the user never gave, or extra words got into the value. | `area = anywhere`, `name = john dot stephens` |
| `extraction` | Whisper transcribed the value correctly, but Llama pulled out the wrong value. This is an **LLM** error, not an ASR error. | |

A row of `music_10` reads like this:
- 85.2% of values were correct.
- 10.7% were substitutions, the dominant error.
- 3.4% were extraction errors.
- About 0.6% were insertions and about 0.06% deletions.

Moving from 10 dB to 5 dB makes substitutions rise. Sidetalk at 5 dB doubles the extraction errors, to 7%. A likely reason is that the background speech confuses the LLM about which words belong to the customer.

Two caveats if you use this table for RQ1:
1. **`insertion` mixes two cases.** It covers both "a whole slot was invented" and "extra words inside a value." If the difference matters for your write-up, split it.
2. **Rows are pooled across all 10 policies.** The same first utterance is counted about 10 times. The fractions are still fine, but don't report the raw counts as independent samples.


---


下面是在 PACE 上跑新代码的步骤。所有命令都来自 fgao 上的 [jobs/README.md](jobs/README.md) 和 job 脚本，我已经对照过了。

## 第 0 步：把代码送到 PACE

合并 commit `8af38a0` 目前只在你的电脑上，PACE 拿不到。在本地执行：

```bash
git push origin fgao
```

然后登录 PACE，在仓库目录里切到 fgao：

```bash
ssh <gt-user>@login-ice.pace.gatech.edu
cd ~/scratch/ConversationalAI_FinalProj
git status                   # 先看看 PACE 上有没有没提交的改动（通常只有 logs/）
git fetch origin
git checkout fgao
git pull origin fgao
mkdir -p logs
```

如果 PACE 上的目录不是 git clone（当初是用 scp 传上去的），就再 scp 一次，或者直接 `git clone -b fgao` 一份新的。

**环境只需要配置一次。** 之前 smoke test 在 PACE 上跑过，说明 `~/scratch/envs/u2r` 已经有了，MUSAN 也已经链接到 `datasets/musan`。如果 `git pull` 之后报缺少某个包，再运行一次 `bash jobs/setup_env.sh`。

## 第 1 步：smoke test（约 30–60 分钟）

```bash
sbatch jobs/smoke_test.sbatch
squeue -u $USER                       # 看排队和运行状态
tail -f logs/smoke-<jobid>.out
```

它分 6 步运行，从最小的部分开始：单元测试 → 音频链路 → 一段不用 LLM 的对话 → 启动 vLLM → 完整流程 → mock 评估。重点看两处：
- **第 1 步**应该显示 `Ran 66 tests ... OK`。
- **第 5 步**打印的对话里，category 类槽位应该不再被要求拼写，打字之后应该有读回确认。

## 第 2 步：小规模 clean 实验，确认修复有效

这一步回答的问题是：**在真实音频下，confirm 和 type 的成功率有没有明显高于 accept？** 跳过 replay，速度快很多：

```bash
sbatch --export=ALL,PHASE=fit,N=20,SEEDS=0,TAG=clean_check,\
EXTRA="--conditions clean noise:10 --policies accept confirm spell type --no-replay" \
  jobs/run_phase.sbatch
```

跑完后，`logs/run-<jobid>.out` 的末尾会有一张成功率表，可以直接和 midterm 对比。midterm 在 clean 条件下的成功率是：accept 23%、confirm 40%、spell 3%、type 30%。如果 confirm 和 type 达不到 70% 左右，就把日志拿回来，我们继续查。

## 第 3 步：正式实验（第 2 步通过后再跑）

```bash
# fit：train 集的 goals，clean 加 4 个 SNR，带 replay，每个 seed 一个 job
for s in 0 1 2; do sbatch --export=ALL,PHASE=fit,N=50,SEEDS=$s,TAG=fit_s$s jobs/run_phase.sbatch; done

# 三个 job 都完成后，在登录节点上训练（CPU，约 1 分钟）
source /usr/local/pace-apps/manual/packages/anaconda3/2023.03/etc/profile.d/conda.sh && conda activate ~/scratch/envs/u2r
python -m assistant_agent.train --attempts logs/fit_s*/attempts.jsonl --replays logs/fit_s*/replays.jsonl --out models/fit

# eval：test 集的 goals，music 和 sidetalk 条件，所有 policy
for s in 0 1 2; do sbatch --export=ALL,PHASE=eval,N=50,SEEDS=$s,MODELS=models/fit,TAG=eval_s$s jobs/run_phase.sbatch; done

# 合并三个 seed 的结果，然后出表
python -m assistant_agent.export logs/eval_s0 logs/eval_s1 logs/eval_s2 --out logs/eval_all
cd error_scripts && python evaluate.py --turns ../logs/eval_all/eval_turns.jsonl \
  --goals ../logs/eval_all/goals.json --slots ../logs/eval_all/eval_slots.jsonl --out ../results/final
```

eval 是最大的一组 job：12 个 policy × 4 个条件 × 50 个 goal。如果超过 8 小时的时限，可以用 `EXTRA="--conditions music:10 music:5"` 或 `EXTRA="--policies u2r accept confirm"` 把它拆成更小的 job。

## 两个需要注意的默认值

- **`--typo-review` 默认是 0.8**（fgao 设的）：用户会自己发现并改掉 80% 的打字错误，再加上读回确认，TYPE 会变得非常可靠。这是一个建模假设，报告里要写明。最好再跑一组 `EXTRA="--typo-review 0"` 作为敏感性分析。
- **GPU**：脚本申请的是 `gpu:H100:1`。如果课程分配的是更小的卡，`common.sh` 会改成只启动 Llama，让它同时扮演顾客和 agent，并在日志里打一条警告。这时顾客和 agent 用的是同一个模型，实验设计就变了，要留意。


---

你的理解基本对，有两点要修正：

- **smoke test 不产生实验数据**，它只检查整条流水线能不能跑通（TTS、Whisper、LLM、各种日志）。clean_check 也一样，只是用小规模跑一次，确认修完的 bug 真的生效了。
- **fit 的主要目的不是看指标，而是产出训练数据**。ECE 和 AUROC 是用来检查训练得好不好的，相当于一道关卡。真正的实验结果都来自 eval。

所以整个流程就是机器学习里标准的“训练集 / 测试集”做法：

```
smoke test → fit（产生训练数据）→ train（训练 p̂ 和 r/e/c）→ eval（在没见过的数据上比较各个 policy）→ evaluate.py（统计检验、画图）
```

## 数据是怎么来的

我们没有现成的录音数据集，所有对话都是**模拟出来的**：

1. **目标（goal）**：从 MultiWOZ 2.2 抽一个订餐厅或订酒店的需求，比如“周一 14:45，8 个人，中心区非洲菜”，再加上合成的姓名、邮箱、电话。
2. **机器人客户**（Qwen）按这个 goal 说话。
3. Kokoro TTS 把话变成语音，再按“条件”混入噪声，然后交给 Whisper 识别。
4. **agent**（Llama）从识别出的文字里抽取槽位值，再决定怎么处理每个值。

因为每个 goal 都有标准答案，所以每个值听没听对、整段对话有没有成功，都能自动判分。

| | fit | eval |
|---|---|---|
| goal 来源 | MultiWOZ **train** split | MultiWOZ **test** split |
| 规模 | 50 个 goal × 3 个 seed | 50 个 goal × 3 个 seed |
| 条件 | clean，加上 MUSAN noise 20/15/10/5 dB | **music** 10/5 dB，**sidetalk**（旁边有人说话）10/5 dB |
| policy | 只有 accept，外加 save-point 回放 | 12 个 policy 全部跑 |
| 用途 | 训练 p̂ 和 r/e/c | 比较各 policy 的效果 |

eval 用的 goal 和噪声类型在 fit 里**都没出现过**。这是为了检验：在白噪声这类背景噪声上训练出来的 p̂，遇到音乐和人声干扰时还准不准。这正是项目要回答的问题之一。

## 什么是“条件”（condition）

条件就是**听觉环境**，由噪声类型和信噪比（SNR）组成，写作 `类型:SNR`。

- `clean`：没有噪声
- `noise:10`：MUSAN 的背景噪声，SNR 为 10 dB
- `music:5`：带人声的音乐，SNR 为 5 dB（更吵）
- `sidetalk:5`：旁边有别人在说话，SNR 为 5 dB

SNR 越低，噪声越大，Whisper 越容易听错。

## 什么是 policy

policy 是 agent 听到一个值之后，**决定怎么处理的规则**。可选的动作有四个：直接接受（accept）、复述确认（confirm）、让客户拼写（spell）、让客户打字（type）。

| 类别 | policy | 怎么做 |
|---|---|---|
| 固定策略（基线） | `accept` | 什么都不确认，听到什么就记什么 |
| | `confirm` / `spell` / `type` | 每个值都确认，或都让客户拼写、都让客户打字 |
| | `typed` | 一开始就让客户全部打字，完全不用语音 |
| 看置信度 | `threshold:-0.5` | Whisper 原始置信度低于 -0.5 时让客户打字 |
| | `threshold-confirm:-0.5` | 同上，但改成复述确认 |
| | `phat-confirm:0.2` | 校准后的 p̂ 大于 0.2 时复述确认 |
| 我们的方法 | `u2r` | 用 p̂ 和 r/e/c 算出每个动作的期望代价，选代价最小的。一次听错的代价按 60 秒算 |
| | `u2r-notype` | 不允许打字的 U2R（比如客户在开车） |
| | `u2r:30` / `u2r:120` | 把一次听错的代价改成 30 秒或 120 秒，看结论对这个参数敏不敏感 |

## 为什么 eval 是 policy × 条件

项目要回答的问题是：**哪种策略在哪种环境下最好，U2R 是否在各种环境下都比基线好？** 所以每个 policy 都要在每个条件下各跑一遍，一共 12 × 4 = 48 个格子，每格 50 个对话 × 3 个 seed。

而且所有 policy 用的是**同一批 goal、同一个 seed、同一段噪声**，唯一的区别就是策略。这样就能做配对比较：同一个对话，U2R 成功而 accept 失败，差别只可能来自策略。这正是 evaluate.py 里配对 bootstrap 和 Holm 校正检验的前提。

## 为什么 fit 只跑 accept，再加回放

U2R 需要知道“如果当时选了 confirm、spell 或 type，结果会怎样”（也就是 r/e/c）。做法是：用 accept 跑一遍主线，让错误自然发生；在每个值被听到的那一刻存一个**存档点（save point）**，再从这个存档点分别把 confirm、spell、type 各试一遍。

这样，同一个听错的值在三种修复方式下的结果都能看到，得到的 r/e/c 就是公平的对比。这就是那 6108 条 replay 数据的来源。