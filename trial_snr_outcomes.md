# Trial: SNR-conditioned repair outcome model (not adopted)

Date: 2026-12-01. Data: fit `logs/fit_s{0,1,2}` (jobs 7446896–98), eval `logs/eval_s{0,1,2}_{music,side}` (jobs 7458190–95), models `models/fit`. The code for this trial was reverted, and this note is the only record of it.

## Why we tried it

In the main eval, the default U2R policy (C_w = 60 s) did **not** win on its own objective, *effort + C_w × wrong commits* per dialogue:

| policy | success | wrong/dlg | effort s/dlg | cost (C_w=60) |
|---|---|---|---|---|
| phat-confirm:0.2 | 60.5% | 0.53 | 20.1 | **51.9** |
| u2r | 50.0% | 0.62 | 17.0 | 54.2 |
| threshold-confirm:-0.5 | 54.7% | 0.63 | 16.8 | 54.6 |
| accept | 34.0% | 0.98 | 0.0 | 58.8 |

The cause is spelling. U2R chose `spell` for 554 of 598 emails, because the fit replays gave spell|email r = 0.80, e = 0.14. In eval, the measured break rate on held-out noise was much higher:

| | fit (pooled) | music:10 | music:5 | sidetalk:10 | sidetalk:5 |
|---|---|---|---|---|---|
| spell\|email e | 0.14 | 0.24 | 0.43 | 0.29 | 0.47 |
| spell\|name e | 0.21 | 0.27 | 0.44 | 0.36 | 0.65 |
| confirm\|email e | 0.003 | 0.00 | 0.00 | 0.00 | 0.00 |
| type\|email r | 0.92 | 0.94 | 0.93 | 0.95 | 0.91 |

Confirm and type transferred to the new noise, but spell did not. The fit data showed a trend with noise level: spell|email e was 0.04 when clean, 0.15 at noise:15 and 0.25 at noise:5. The outcome model pooled all conditions into a single r/e per (action, slot type). Music also had a lower estimated SNR (median 10–14 dB) than anything in fit (noise:5 ≈ 17 dB). The hypothesis was therefore that **conditioning r/e on the estimated SNR would make U2R stop spelling in loud audio.**

## What was implemented

- **Outcome model.** In `assistant_agent/outcomes.py`, each (action, slot type) cell also stored r(snr) and e(snr). Each was a one-feature logistic regression on the turn's `snr_est`:
  - x = (clip(snr, 0, 40) − 25) / 10
  - fitted by Newton's method, with one pseudo-success and one pseudo-failure (the Beta(1,1) of the pooled rate) and an L2 penalty of 1 on the slope
  - fitted only when that side of the cell had at least `min_n` = 20 cases
- **Why a curve, not SNR bins.** Bins cannot extrapolate below the quietest fit condition, and music is quieter than anything in fit.
- **Lookup.** `get(action, slot_type, snr=None)`: with no `snr` it returned the pooled rate. Plain U2R was therefore unchanged; we verified that its pooled r/e were identical.
- **New policies.** `u2r-snr`, `u2r-snr-notype` and `u2r-snr:<C_w>` passed `features.snr_est` (known at decision time, so not an oracle). They were exported as `U2R_snr*`.
- **Training.** Retraining on the existing fit data needed no new simulation: `replays.jsonl` already holds `snr_est` and the outcome of every action. All 70 unit tests passed.

## What we found

### 1. The learned curves are almost flat

r / e at a given estimated SNR:

| cell | pooled | 40 dB | 25 dB | 18 dB | 14 dB | 10 dB |
|---|---|---|---|---|---|---|
| spell\|email | 0.80 / 0.14 | 0.85 / 0.09 | 0.79 / 0.14 | 0.76 / 0.17 | 0.75 / 0.19 | 0.73 / 0.21 |
| spell\|name | 0.68 / 0.21 | 0.69 / 0.18 | 0.68 / 0.22 | 0.67 / 0.24 | 0.66 / 0.25 | 0.66 / 0.26 |

At music's SNR the model predicts spell|email e ≈ 0.2. The measured value is about 0.4.

### 2. The turn's SNR does not predict spelling damage; the noise type does

Spell|email e, binned by the turn's estimated SNR:

| snr_est | fit (MUSAN noise) | eval (music / side talk) |
|---|---|---|
| 0–12 dB | 0.17 (n=24) | 0.41 (n=56) |
| 12–15 | 0.24 (34) | 0.36 (72) |
| 15–18 | 0.12 (34) | 0.33 (54) |
| 18–21 | 0.09 (35) | 0.23 (30) |
| 21–25 | 0.24 (49) | 0.32 (37) |
| 25–30 | 0.15 (33) | 0.47 (19) |
| 30–40 | 0.14 (43) | 0.56 (9) |

At the **same** estimated SNR, spelling breaks values 2–3 times as often under music or voices as under stationary noise. Conditioning on first-turn p̂ instead of SNR gives the same picture. For example, for spell|email at p̂ 0.35–0.60, e is 0.11 in fit and 0.37 in eval, and every p̂ bin shows a similar gap. This is plausible: competing speech and sung vocals mask the short letter names ("B"/"D", "M"/"N"), while broadband noise at the same level does not.

None of the features available at decision time (SNR, p̂, Whisper confidence) predicts this, and fit contains no music or speech, so no model trained on fit can learn it.

### 3. Offline estimate of the gain

We re-ran every eval U2R decision with the new model. Each changed decision was scored with the measured outcome rate of the forced policy for the same action, slot type, condition and first-hypothesis correctness:

| policy | decisions changed | Δ wrong/dlg | Δ effort/dlg | Δ cost/dlg |
|---|---|---|---|---|
| u2r-snr (C_w=60) | 162 | −0.020 | −0.4 s | −1.6 s (54.2 → ≈52.6) |
| u2r-snr:120 | 339 | −0.073 | +2.5 s | −6.3 s |
| u2r-snr:30 | 82 | −0.009 | −1.2 s | −1.5 s |
| u2r-snr-notype | 157 | −0.051 | +0.1 s | −2.9 s |

- The main change was 125 email spells → confirm, which helps. Twenty-four names moved from type → spell, which hurts.
- The estimate assumes that a changed action produces the condition's average outcome.
- The direction is right, but the size is small. At C_w = 60, U2R would still be just behind phat-confirm (≈52.6 vs 51.9).

## Decision

We did not adopt it. We did not run the three extra eval jobs (about 1 GPU-hour each), because the expected gain does not change any conclusion. The code was reverted, and the final results use the original pooled outcome model (`models/fit`, `results_final/`).

## What this means for the report

- **Finding.** p̂ transfers to unseen noise types: on music and side talk, ECE is 0.02–0.03 and AUROC is 0.93. **Repair outcomes do not transfer for spoken repairs.** Spelling's break rate rises 2–3× under music and competing speech, even at equal SNR and equal p̂. Confirm and type transfer.
- **Consequence.** U2R's decisions are only as good as r/e. With fit-time r/e, U2R overrates spelling on held-out noise and only ties a simple p̂ threshold. Even so, at C_w = 120 it matches always-confirm success (63.2% vs 64.8%) with 57% less effort (27.5 s vs 63.4 s).
- **Negative result worth one paragraph.** Conditioning r/e on estimated SNR does not fix this, because the damage depends on the noise type, not its level (tables 1–3 above).
- **Future work:**
  - Fit with a mix of noise types, including speech-like interference.
  - Or update r/e online from the first repairs in a new environment. A Beta posterior per cell is cheap, and the outcome of each repair is observed through the customer's reply.
  - Or treat spelling as a high-variance action and choose it with a pessimistic (upper-bound) estimate of e.
