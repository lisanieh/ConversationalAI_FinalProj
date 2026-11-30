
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
