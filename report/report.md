# When Is Switching Modality Worth It? Uncertainty-to-Repair Decisions for Spoken Slot Filling

*ECE 6256 Final Project.* Authors: *[team names]*

## Abstract

A voice assistant that books a hotel or a restaurant has to collect values that speech recognition often gets wrong, such as names and email addresses. When it doubts a value, it can accept it, ask the user to confirm it, ask them to spell it, or switch modality and ask them to type it. Each repair costs the user time, and each one can fail.

We propose **U2R (Uncertainty-to-Repair)**. U2R estimates the probability p̂ that a heard value is wrong, then picks the action with the lowest expected cost: the user's effort plus the expected price of committing a wrong value.

We evaluate U2R in a closed loop:
- An LLM customer pursues MultiWOZ booking goals.
- Its speech is synthesised, mixed with noise and transcribed by Whisper.
- An LLM assistant extracts slot values from the transcripts.

We fit the estimator and the repair-outcome model on stationary noise. We then test on held-out music and competing-speech noise: 7,200 dialogues, 12 policies.

Three findings:
1. **p̂ transfers.** The calibrated p̂ transfers to the unseen noise types: ECE is 0.022–0.032 and AUROC is 0.92–0.94. Asking the LLM how likely it misheard gives ECE ≈ 0.57 and AUROC ≈ 0.56.
2. **U2R beats no repair.** U2R reduces wrong commits in every condition and raises task success over no repair in 3 of 4 conditions. Its repair effort is 17 s per dialogue, against 63 s for always-confirm and 135 s for always-type.
3. **Repair outcomes do not transfer.** U2R does not beat a simple calibrated-p̂ threshold, because spelling breaks values 2–3× more often under music and side talk than in the fit data, even at equal SNR. The bottleneck of decision-theoretic repair is therefore the repair-outcome model, not the error estimate.

## 1. Introduction

Spoken dialogue systems collect *slot values* from the user: the booking day, the number of people, and the name, email and phone number for the reservation. Category values such as "south" or "Tuesday" come from a small vocabulary and are usually recognised correctly. Open-vocabulary entities are not:
- In our fit data, 52% of spoken email addresses and 27% of names were wrong after recognition and extraction.
- Fewer than 2% of category, number, day and time values were wrong.

A wrong committed value is expensive: a booking under the wrong name, or a confirmation sent to the wrong address.

Systems handle this with **repair** sub-dialogues. The usual repertoire is:
- **accept** the value as heard;
- **confirm** it ("Is that Megan Chang?");
- ask the user to **spell** it letter by letter;
- **switch modality** and ask the user to **type** it.

The repairs differ in effort, in how often they fix a wrong value, and in how often they *break* a right value. A misheard confirmation answer, or a misrecognised letter, can turn a correct value into a wrong one. Typing is the most reliable, but it is slow, it interrupts a hands-free interaction, and some users cannot type at all.

The question in the title is therefore a decision problem: **given how sure the system is about a value, which repair is worth its cost?** We make the trade-off explicit (Section 3) and answer four research questions:

- **RQ1.** What kinds of errors does the speech pipeline make on slot values, and how does noise change them?
- **RQ2.** Can a light-weight estimator predict, per value, whether it is wrong, with calibrated probabilities that hold under unseen noise?
- **RQ3.** Does choosing repairs by expected cost (U2R) beat fixed repair strategies and confidence-threshold rules on task success, wrong commits and user effort?
- **RQ4.** Is an LLM's own judgement ("how likely did I mishear this?") a usable substitute for the estimator?

## 2. Related work

- **Error handling in spoken dialogue.** Detecting and recovering from recognition errors with confidence-based confirmation is a long-standing topic (e.g. Bohus & Rudnicky, 2005). The classic rule confirms a value when the recogniser's confidence falls below a threshold. Our "Conf→confirm" and "Conf→type" baselines implement that rule.
- **Calibration.** Probabilities from discriminative models are often mis-calibrated. Temperature scaling (Guo et al., 2017) is a simple post-hoc fix, and we use it for p̂.
- **Simulation.** We build on MultiWOZ 2.2 goals (Zang et al., 2020), Whisper (Radford et al., 2023), and the MUSAN noise corpus (Snyder et al., 2015).

Our contribution is to combine a calibrated error estimate with a measured repair-outcome model and a modality switch in one expected-cost rule, and to test whether both halves transfer to unseen acoustic conditions.

## 3. Method

### 3.1 Expected cost of a repair

For a heard value with estimated error probability p̂, U2R scores each action a ∈ {accept, confirm, spell, type}:

  **E[C(a)] = c_a + p̂ · (1 − r_a) · C_w + (1 − p̂) · e_a · C_w**   (1)

- **c_a** is the user's effort for the action, in seconds. It is 0 for accept.
- **r_a** = P(the repair fixes the value | the value was wrong).
- **e_a** = P(the repair breaks the value | the value was right).
- **C_w** is the cost of committing a wrong value, also in seconds of user time. The default is C_w = 60 s ("a wrong booking costs about a minute to notice and fix"). We sweep it to 30 s and 120 s.

U2R picks the action with the lowest expected cost among those allowed:
- Spelling is only offered for names and emails.
- Typing is not offered once the customer has said they cannot type.

Setting E[C(spell)] = E[C(type)] gives a closed-form switching threshold p\* (`policies.py`). With the fitted parameters, the C_w = 60 rule is:

| slot | accept | confirm | spell | type |
|---|---|---|---|---|
| name | p̂ < 0.39 | — | — | p̂ ≥ 0.39 |
| email | p̂ < 0.34 | 0.34 ≤ p̂ < 0.39 | p̂ ≥ 0.39 | — |

r, e and c are estimated per (action, slot type), as described in Section 3.3.

### 3.2 Error estimator p̂

p̂ is an L2-regularised logistic regression (C = 1) over:
- the slot type, one-hot;
- six Whisper features of the value's words:
  - minimum and mean token log-probability;
  - agreement across K = 5 sampled transcripts (temperature 0.7);
  - no-speech probability;
  - compression ratio;
  - an SNR estimate.

The model is fit on 60% of the fit-phase goals and calibrated by temperature scaling on another 20% (T = 1.04). It is tested on the last 20%; the split is by goal, so the same goal is never in two splits.

The largest standardised weights are the slot type (email +3.1, name +2.6, number −1.9), mean log-probability (−0.93) and sample agreement (−0.36). The SNR estimate gets almost no weight (+0.02).

### 3.3 Repair-outcome model (r, e, c)

We measure the outcome of each repair with **save-point replays**:
1. During each fit dialogue, the state is saved every time a value is heard.
2. From that save point, the dialogue is replayed three times, once each with confirm, spell and type forced for that value.
3. The final value and the user's seconds are recorded for each branch.

Every heard value is therefore tried under every action, so the comparison is paired value by value.

The rates use Beta(1, 1) smoothing. A cell with fewer than 20 examples on either side falls back to the pooled rate for the action. Customers who cannot type (20%) fall back to spelling, so TYPE's r/e/c already include that fallback.

Fitted values (6,108 replays):

| action \| slot | r (fixes) | e (breaks) | c (s) |
|---|---|---|---|
| confirm \| email | 0.71 | 0.003 | 14.3 |
| confirm \| name | 0.35 | 0.002 | 8.2 |
| spell \| email | 0.80 | 0.14 | 11.2 |
| spell \| name | 0.68 | 0.22 | 8.6 |
| type \| email | 0.92 | 0.075 | 23.8 |
| type \| name | 0.96 | 0.037 | 20.4 |
| confirm \| * (pooled) | 0.59 | 0.000 | 7.8 |
| type \| * (pooled) | 0.92 | 0.012 | 18.8 |

What the table shows:
- **Confirm** almost never breaks a value. It fixes a wrong name only 35% of the time, because the user says "no" and the re-ask is misheard again.
- **Spelling** fixes most wrong values, but it breaks 14–22% of right ones.
- **Typing** is the most reliable, and it is the slowest.

### 3.4 Baselines

| name | rule |
|---|---|
| No repair | accept every value |
| Always confirm / spell / type | the same repair for every value (spell becomes confirm on non-spellable slots) |
| Typed input | every slot is asked by typing from the start |
| Conf→type | raw Whisper mean log-probability < −0.5 → type, else accept |
| Conf→confirm | raw Whisper mean log-probability < −0.5 → confirm, else accept |
| p̂→confirm | calibrated p̂ > 0.2 → confirm, else accept (same estimator as U2R, no cost model) |
| U2R C_w=30 / 120 | U2R with a cheaper / dearer wrong commit |
| U2R no-type | U2R without the type action (speech only) |

p̂→confirm isolates what Eq. (1) adds on top of the estimator.

## 4. Experimental setup

### 4.1 Closed-loop simulation

```
goal (MultiWOZ + Faker contact) → customer LLM (Qwen2.5-7B-Instruct)
   → Kokoro TTS (goal-specific voice) → MUSAN noise at the condition's SNR → Whisper small.en
   → assistant LLM extractor (Llama-3.1-8B-Instruct) → features → p̂ → policy → next assistant turn
```

**The customer.**
- Its goal is a MultiWOZ 2.2 hotel or restaurant user state, plus a synthetic name, email and phone number.
- It answers in natural language.
- When asked to spell, it spells the value letter by letter through TTS.
- When asked to type, it types with a 2% per-character typo rate and reviews its typing.
- 20% of customers cannot type.

**The assistant.**
- It uses Llama to extract values from the transcript.
- It decodes spelled and typed answers with deterministic rules.
- It asks one question per turn.

Using different LLM families for the customer and the assistant keeps the assistant from "understanding itself".

**Effort.** Effort is measured in customer seconds and computed from:
- TTS durations;
- speaking at 2.5 words/s and listening at 2.7 words/s;
- spelling at 1.6 units/s;
- typing at 3 characters/s, plus a 4 s modality switch;
- 0.5 s latency per turn.

### 4.2 Data and conditions

The fit and eval phases use **disjoint goals and disjoint noise types**. Nothing from eval is used for fitting.

| | fit | eval |
|---|---|---|
| goals | 50 MultiWOZ 2.2 *train* goals | 50 MultiWOZ 2.2 *test* goals |
| noise | clean; MUSAN *noise* at 20 / 15 / 10 / 5 dB | MUSAN *music* at 10 / 5 dB; MUSAN *speech* ("side talk") at 10 / 5 dB |
| policies | accept, with save-point replays of all repairs | all 12 policies in Section 3.4 |
| seeds | 3 | 3 (same goal, voice and can-type trait under every policy) |
| size | 750 dialogues, 6,111 spoken values (10.8% wrong at first hearing) | 7,200 dialogues (150 per condition × policy) |

Fitting needs no labelled audio, because the simulator knows the true value of every slot.

### 4.3 Metrics and statistics

**Metrics.**
- **Task success**: every goal slot is correct in the final state. This is the primary metric.
- **Wrong-commit rate**: the share of committed values that are wrong.
- **Repair effort**: the seconds spent in repair sub-dialogues per dialogue.
- **JGA**: turn-level joint goal accuracy against the state the customer has expressed so far.
- **Estimator quality**: ECE (15 bins), Brier score and AUROC.

JGA is strict per turn, so it is low for every policy (0.12–0.30). It also penalises policies that hold a value back while repairing it, so we report it only for completeness.

**Statistics.**
- Policies are compared **paired** on the same (goal, seed).
- We report a paired bootstrap 95% CI of the difference (B = 1000) and a sign-flip permutation p-value.
- We apply a Holm correction over the 11 comparisons within each (condition, metric).
- Per-policy CIs use a bootstrap clustered by dialogue.
- Estimator metrics are computed on the no-repair policy only. Every policy hears the same opening turns, so pooling them would count each heard value up to 12 times.

## 5. Results

### 5.1 RQ1: What goes wrong

Share of heard values per outcome (eval, no-repair rows, n ≈ 1,165 per condition):

| condition | correct | substitution | extraction | insertion | deletion |
|---|---|---|---|---|---|
| music 10 dB | 88.8% | 9.6% | 1.1% | 0.4% | 0.1% |
| music 5 dB | 87.6% | 10.8% | 1.3% | 0.3% | 0.1% |
| side talk 10 dB | 87.9% | 9.4% | 2.0% | 0.6% | 0.1% |
| side talk 5 dB | 83.7% | 12.0% | 3.6% | 0.6% | 0.1% |

**Substitutions dominate**: words are misheard rather than dropped. Examples are "Stephens" heard as "Stevens" and "Megan" as "Meghan".

Errors concentrate on open-vocabulary slots. In the fit data, 52% of emails and 27% of names were wrong at first hearing, against ≤ 1.8% for every other slot type.

**Side talk** at 5 dB triples the *extraction* errors relative to music at 10 dB (3.6% vs 1.1%). In these cases Whisper transcribes the value but the LLM picks the wrong one. Plausibly, the background talker's words compete with the customer's words in the transcript.

### 5.2 RQ2 and RQ4: Error estimation

| condition | p̂ ECE [95% CI] | p̂ Brier | p̂ AUROC | LLM ECE | LLM Brier | LLM AUROC | base rate |
|---|---|---|---|---|---|---|---|
| music 10 dB | 0.026 [0.022, 0.048] | 0.057 | 0.931 | 0.586 | 0.481 | 0.559 | 11.0% |
| music 5 dB | 0.022 [0.020, 0.046] | 0.060 | 0.942 | 0.575 | 0.478 | 0.553 | 12.2% |
| side talk 10 dB | 0.032 [0.025, 0.052] | 0.062 | 0.924 | 0.583 | 0.481 | 0.554 | 11.5% |
| side talk 5 dB | 0.022 [0.020, 0.049] | 0.071 | 0.932 | 0.555 | 0.463 | 0.597 | 15.2% |

**p̂ is well calibrated on noise types it never saw.** ECE is 0.02–0.03, and the reliability curve follows the diagonal (Figure 3, left).

On the fit-condition test split it scored ECE 0.063 and AUROC 0.82. The eval numbers are, if anything, better, so calibration did not degrade under the shift.

Per error type, AUROC is:
- 0.93–0.94 for substitutions;
- 0.94–0.96 for insertions;
- 0.87–0.95 for extraction errors.

Extraction errors are the hardest, because Whisper's confidence cannot see a mistake the LLM makes after recognition.

**The LLM's self-assessment is not usable (RQ4).** Llama reports a high probability of mishearing for most values, so its ECE is about 0.57 (Figure 3, right). It barely ranks wrong values above right ones (AUROC 0.55–0.60). Its substitution AUROC is 0.54–0.59, and substitutions are the dominant error type.

### 5.3 RQ3: Repair policies

**Task success (%)**, 150 dialogues per cell:

| policy | music 10 | music 5 | side talk 10 | side talk 5 | repair effort (s/dlg, mean of 4) |
|---|---|---|---|---|---|
| Typed input | 86.7 | 85.3 | 87.3 | 86.0 | 76.6 |
| Always type | 86.7 | 84.0 | 80.7 | 79.3 | 135.3 |
| Always confirm | 76.0 | 62.7 | 69.3 | 51.3 | 63.4 |
| **U2R C_w=120** | 72.7 | 60.7 | 68.0 | 52.0 | 27.5 |
| p̂→confirm | 66.7 | 62.0 | 64.0 | 50.7 | 20.1 |
| Conf→type | 60.7 | 60.7 | 66.7 | 56.0 | 30.7 |
| Conf→confirm | 57.3 | 55.3 | 60.0 | 46.7 | 16.8 |
| **U2R (C_w=60)** | 60.0 | 49.3 | 54.7 | 36.7 | 17.0 |
| U2R no-type | 56.7 | 46.0 | 48.0 | 28.7 | 13.3 |
| U2R C_w=30 | 52.7 | 41.3 | 48.7 | 31.3 | 10.2 |
| Always spell | 54.0 | 29.3 | 41.3 | 16.7 | 60.3 |
| No repair | 38.0 | 35.3 | 39.3 | 25.3 | 0.0 |

The per-cell 95% CIs are about ±10 points.

**Wrong-commit rate**, the share of committed values that are wrong:

| policy | music 10 | music 5 | side talk 10 | side talk 5 |
|---|---|---|---|---|
| Typed input | 0.019 | 0.027 | 0.020 | 0.024 |
| Always type | 0.017 | 0.022 | 0.025 | 0.030 |
| U2R C_w=120 | 0.060 | 0.081 | 0.065 | 0.092 |
| Always confirm | 0.061 | 0.082 | 0.067 | 0.101 |
| p̂→confirm | 0.072 | 0.090 | 0.082 | 0.111 |
| Conf→type | 0.086 | 0.084 | 0.076 | 0.090 |
| U2R (C_w=60) | 0.080 | 0.109 | 0.096 | 0.121 |
| Conf→confirm | 0.092 | 0.107 | 0.091 | 0.119 |
| No repair | 0.133 | 0.145 | 0.140 | 0.176 |

**Paired tests, U2R (C_w=60) vs each baseline.** Each cell counts conditions out of 4 in which U2R is significantly *better / worse* after Holm correction; the rest are n.s. Higher success, fewer wrong commits and less effort count as better.

| vs | task success | wrong commits | repair effort |
|---|---|---|---|
| No repair | **3 better** / 0 | **4 better** / 0 | 0 / 4 worse |
| Always spell | **2 better** / 0 | **3 better** / 0 | **4 better** / 0 |
| Always confirm | 0 / 4 worse | 0 / 3 worse | **4 better** / 0 |
| Always type | 0 / 4 worse | 0 / 4 worse | **4 better** / 0 |
| Typed input | 0 / 4 worse | 0 / 4 worse | **4 better** / 0 |
| Conf→type | 0 / 1 worse | 0 / 3 worse | **4 better** / 0 |
| Conf→confirm | 0 / 0 | 0 / 0 | 0 / 0 |
| p̂→confirm | 0 / 2 worse | 0 / 1 worse | **3 better** / 0 |
| U2R no-type | **2 better** / 0 | **4 better** / 0 | 0 / 4 worse |
| U2R C_w=30 | 0 / 0 | **4 better** / 0 | 0 / 4 worse |
| U2R C_w=120 | 0 / 4 worse | 0 / 4 worse | **4 better** / 0 |

![Task success vs repair effort](figs/success_vs_effort.png)

*Figure 1. Task success against repair effort per dialogue, pooled over the four eval conditions (600 dialogues per policy).*

**Reading the results.**

1. **U2R is a low-effort operating point that clearly beats doing nothing.** Against no repair, U2R lowers wrong commits in all four conditions and raises task success by 11–22 points; the increase is significant in three. It spends 17 s per dialogue on repairs, about a quarter of always-confirm and an eighth of always-type.

2. **C_w moves U2R along the success–effort frontier as intended.** Success rises monotonically from C_w = 30 to 60 to 120 (43% → 50% → 63% pooled), and so does effort (10 → 17 → 27 s).
   - At C_w = 120, U2R is within 2 points of always-confirm's success (63.2% vs 64.8% pooled) and has fewer wrong commits.
   - It gets there with **57% less effort** (27.5 s vs 63.4 s).
   - It also has the lowest wrong-commit rate of all speech-only policies in every condition.

3. **Typing is the most reliable repair, but it is expensive.** Always-type and typed input reach 80–87% success at 77–135 s of effort. The gap between them and every speech-only policy is the price of staying hands-free. Typing all the way from the start (typed input) is cheaper than typing as a repair (always type), because a repair adds a speech turn plus the modality switch.

4. **Removing TYPE hurts.** U2R without the type action loses 3–8 points of success. The loss is significant in both side-talk conditions, where U2R would otherwise type uncertain names.

5. **U2R does not beat the calibrated threshold.** p̂→confirm uses the same estimator but no cost model:
   - It ties U2R on success in two conditions and beats it in the two 5 dB conditions.
   - U2R uses less effort in three conditions.

   Figure 2 makes the same point in U2R's own currency. It plots the *realised* cost per dialogue, effort + C_w × wrong commits, for every C_w. Each U2R variant is shown at the C_w it was run with:
   - At C_w = 120, U2R has the lowest realised cost of all policies (79.5 s vs 83.3 s for p̂→confirm).
   - At C_w = 60 it is third (54.5 s vs 51.7 s).
   - At C_w = 30, no repair is cheapest. U2R's repairs were worth less than U2R expected.

![Realised cost vs C_w](figs/cost_vs_cw.png)

*Figure 2. Realised cost per dialogue (repair effort + C_w × wrong commits), pooled over the eval conditions. Lines: fixed and threshold policies evaluated at every C_w. Dots: U2R run with that C_w.*

### 5.4 Why U2R under-delivers: repair outcomes do not transfer

At C_w = 60, U2R spelled **554 of the 598 emails** it heard, because the fit replays said spelling an email fixes 80% of wrong values and breaks only 14% of right ones. On held-out noise, the outcomes measured in the eval runs tell a different story:

| | fit (pooled) | music 10 | music 5 | side talk 10 | side talk 5 |
|---|---|---|---|---|---|
| spell \| email, e | 0.14 | 0.24 | 0.43 | 0.29 | 0.47 |
| spell \| name, e | 0.21 | 0.27 | 0.44 | 0.36 | 0.65 |
| confirm \| email, e | 0.003 | 0.00 | 0.00 | 0.00 | 0.00 |
| type \| email, r | 0.92 | 0.94 | 0.93 | 0.95 | 0.91 |

Confirm and type behave as in fit. **Spelling breaks values two to three times as often under music and competing speech.** That explains three earlier results:
- always-spell has the worst success of any repair policy;
- U2R loses to p̂→confirm at 5 dB;
- the C_w = 30 point sits above no repair in Figure 2.

**Trial: conditioning r and e on SNR.** In fit, the break rate of spelling grew as the noise got louder (spell|email e = 0.04 clean, 0.25 at 5 dB). We therefore tried conditioning r and e on the turn's SNR estimate, with a logistic curve per (action, slot type). It did not help.
- The fitted curves were almost flat: e(spell|email) ≈ 0.21 at 10 dB, against 0.4 measured.
- Binned by the estimated SNR, spelling breaks emails 2–3× more often in eval than in fit *at the same SNR*. The same holds when binned by p̂.
- An offline re-scoring of U2R's eval decisions predicted a gain of only 1.6 s per dialogue at C_w = 60 (54.2 → ≈ 52.6), still behind p̂→confirm.

We did not adopt the change. Details are in `trial_snr_outcomes.md`.

The damage depends on the **type** of interference, not its level. Sung vocals and competing talkers mask the short letter names ("B"/"D", "M"/"N") that spelling relies on, while broadband noise at the same level does not. No feature available at decision time captures this, and the fit data contains no music or speech, so no model fit on it can learn it.

## 6. Discussion

**Which half of the decision transferred.** U2R's decision has two halves:
- **"How likely is the value wrong?"** p̂ answers this, and it transfers to the new noise types: it is calibrated, and its AUROC is above 0.92.
- **"What will each repair do to it?"** The r/e/c model answers this, and it does not transfer for the repair that depends most on the acoustics, spelling.

Because Eq. (1) trusts r and e completely, a single wrong cell (spell|email, e) moves hundreds of decisions in the wrong direction. A threshold rule that only ever confirms is immune to this, because confirmation outcomes are stable across noise types. This is why the simpler rule ties or wins.

**When is switching modality worth it?**
- In our data, typing is the only repair whose reliability survives every noise condition (r ≈ 0.92–0.95, e ≤ 0.08).
- Its cost, about 20 s per value including the switch, pays off only when a wrong commit is expensive (C_w around 120 s) or the value is very likely wrong.
- U2R at C_w = 120 types 11.5% of values, mostly names, and confirms or spells the rest. That gives the best realised cost of any policy at that C_w.
- For a cheap wrong commit (C_w ≤ 30), no repair at all is cheapest.

**Limitations.**
- **Simulated users.** The customer is an LLM with TTS. Real users speak differently, may spell with code words, and have their own typing speed. Effort is computed from a model, not timed.
- **Small sample.** 50 test goals × 3 seeds gives per-cell CIs of about ±10 points on task success. Some differences (U2R vs Conf→confirm, U2R vs C_w = 30 on success) are not resolved.
- **Noise.** Fit and eval differ in noise type *and* in level: music's estimated SNR (median 10–14 dB) is lower than anything in fit. The SNR trial suggests that type, not level, drives the gap, but the two are not fully separated.
- **JGA.** Turn-level JGA is low for every policy. It penalises the pending state during repairs, so it is not a good measure of repair quality.

**Future work.** All three directions aim at the outcome model:
1. **Fit with mixed interference**, including speech and music, so r and e are learned under the conditions that matter.
2. **Update r/e online.** A Beta posterior per (action, slot type), updated from the outcome of each repair, is cheap, and the outcome is visible in the customer's reply.
3. **Be pessimistic about high-variance repairs.** Choose spelling against an upper confidence bound on e, so that it is not over-trusted when the environment changes.

## 7. Conclusion

We framed repair choice in spoken slot filling as an expected-cost decision between accepting, confirming, spelling and typing, and tested it end to end on noise the system had not seen.

- A calibrated per-value error estimate is practical and robust: ECE ≈ 0.03 and AUROC ≈ 0.93 under unseen music and side talk. An LLM's self-reported confidence is not a substitute.
- Choosing repairs by expected cost gives a tunable trade-off. At a high price of error it matches always-confirm's success at 57% less effort.
- Its advantage over a simple calibrated threshold disappears when the repair outcomes it was fit on stop holding. In our data, spelling failed 2–3× more often under music and speech than under stationary noise.

**Switching modality is worth it when errors are expensive. Deciding *when* requires knowing how each repair behaves in the current environment, not only how likely an error is.**

## References

- D. Bohus and A. I. Rudnicky. Sorry, I didn't catch that! An investigation of non-understanding errors and recovery strategies. *SIGdial*, 2005.
- C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger. On calibration of modern neural networks. *ICML*, 2017.
- S. Holm. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2):65–70, 1979.
- A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey and I. Sutskever. Robust speech recognition via large-scale weak supervision. *ICML*, 2023.
- D. Snyder, G. Chen and D. Povey. MUSAN: A music, speech, and noise corpus. arXiv:1510.08484, 2015.
- X. Zang, A. Rastogi, S. Sunkara, R. Gupta, J. Zhang and J. Chen. MultiWOZ 2.2: A dialogue dataset with additional annotation corrections and state tracking baselines. *NLP4ConvAI Workshop*, 2020.
- Qwen Team. Qwen2.5 technical report. arXiv:2412.15115, 2024.
- Llama Team, AI @ Meta. The Llama 3 herd of models. arXiv:2407.21783, 2024.

## Appendix A: Reliability diagrams

| p̂ (music 5 dB) | LLM self-assessment (music 5 dB) |
|---|---|
| ![](figs/reliability_music_5_p_hat.png) | ![](figs/reliability_music_5_p_llm.png) |

*Figure 3. Reliability diagrams on held-out music at 5 dB. The diagrams for the other three conditions are in `results_final/`.*

## Appendix B: Reproducing the results

| step | command / file |
|---|---|
| fit (per seed, PACE) | `sbatch jobs/run_phase.sbatch` with `PHASE=fit N=50 SEEDS=<s>` → `logs/fit_s{0,1,2}` |
| train | `python -m assistant_agent.train --attempts logs/fit_s*/attempts.jsonl --replays logs/fit_s*/replays.jsonl --out models/fit` |
| eval (per seed × noise) | `PHASE=eval` with `--estimator models/fit/estimator.json --outcomes models/fit/outcomes.json` → `logs/eval_s{0,1,2}_{music,side}` |
| merge | `python -m assistant_agent.export logs/eval_s*_* --out logs/eval_all` |
| tables | `cd error_scripts && python evaluate.py --turns ../logs/eval_all/eval_turns.jsonl --goals ../logs/eval_all/goals.json --slots ../logs/eval_all/eval_slots.jsonl --out ../results_final` |
| figures | `python report/make_figures.py` |
