# When Is Switching Modality Worth It? Expected-Cost Repair Decisions for Spoken Slot Filling

Code, results and logs for the ECE 6256 / CS 6604 (Fall 2026) final project.

**U2R** (Uncertainty-to-Repair) estimates the probability p̂ that a heard slot value is wrong. It then picks the repair with the lowest expected cost in user seconds: ACCEPT, CONFIRM, SPELL or TYPE.

We evaluate it in a closed loop:
- An LLM customer (Qwen2.5-7B-Instruct) pursues MultiWOZ 2.2 goals.
- Its speech is synthesised with Kokoro-82M, mixed with MUSAN noise and transcribed by Whisper small.en.
- An LLM agent (Llama-3.1-8B-Instruct) extracts slot values from the transcripts.

The evaluation covers 12 policies, 4 held-out noise conditions, 50 test goals and 3 seeds: 7,200 dialogues.

## Repository layout

| Path | What it is |
|---|---|
| `run_agent.py` | Runs fit or eval dialogues, with replays, for any policies and conditions |
| `assistant_agent/` | Agent: LLM extractor, dialogue state, p̂ estimator, U2R and baseline policies, repairs, read-backs, training (`train.py`), log export (`export.py`) |
| `robot_customer/` | Simulated customer: MultiWOZ goals, Qwen prompts, typing and typo model |
| `script/` | Audio channel: Kokoro TTS, MUSAN mixing, Whisper features |
| `error_scripts/` | Measurement: `evaluate.py` (episode metrics, bootstrap CIs, Holm-corrected tests, ECE/Brier/AUROC, error types, reliability plots) |
| `analysis/paper_tables.py` | Reproduces the paper's Tables 2, 3, 4, 6, the multi-turn numbers, and Figures 2–3 |
| `jobs/` | PACE-ICE Slurm scripts: `setup_env.sh`, `smoke_test.sbatch`, `run_phase.sbatch`, `common.sh` |
| `tests/` | Unit tests (`python -m pytest tests error_scripts/test_metrics.py`) |
| `results_readback/` | **Final run** (with spelled-value read-back): `evaluate.py` outputs |
| `results_final/` | **First full run** (no spelled-value read-back), used for the ablation in Table 3 |
| `figs_readback/` | Figures 2 and 3 of the paper |
| `logs_final/` | Final-run logs: fit and eval dialogues, attempts, replays, the prompts used, configs |
| `models/fit/` | Final estimator (`estimator.json`) and repair-outcome model (`outcomes.json`) |
| `logs/` | First-run logs and smoke tests |

## Setup

The experiments ran on Georgia Tech's PACE-ICE cluster, on one H100 per job.

```bash
git clone https://github.com/lisanieh/ConversationalAI_FinalProj.git
cd ConversationalAI_FinalProj
bash jobs/setup_env.sh                  # conda env in ~/scratch/envs/u2r, caches Whisper, Kokoro and 8 voices
ln -s ~/scratch/musan datasets/musan    # MUSAN corpus (https://www.openslr.org/17/); MultiWOZ 2.2 is in datasets/multiwoz
mkdir -p logs
```

**Dependencies:**
- `requirements.txt` lists the packages.
- `requirements-lock.txt` pins the exact versions of the environment the experiments ran in, with Python 3.11.
- vLLM, which serves both LLMs, comes from the course's shared environment; see `jobs/common.sh`.

To run the analysis only, without GPUs, `pip install -r requirements-lock.txt` (or just `pandas numpy scipy scikit-learn matplotlib`) is enough.

## Reproducing the paper

### Tables and figures from the included results (laptop, about 1 minute)

| Paper item | Command | Output |
|---|---|---|
| Table 1, estimator quality | `cd error_scripts && python evaluate.py --turns ../logs_final/eval_all/eval_turns.jsonl --goals ../logs_final/eval_all/goals.json --slots ../logs_final/eval_all/eval_slots.jsonl --out ../results_readback` (about 15 min; rebuilds every file in `results_readback/` exactly) | `results_readback/estimate_error.csv`, `estimate_by_type.csv` |
| Figure 1, reliability diagrams | same command | `results_readback/reliability_sidetalk_5_{p_hat,p_llm}.png` |
| RQ1 error types | same command | `results_readback/mistake_types.csv` |
| Table 2, multi-turn numbers, Table 6 | `python analysis/paper_tables.py` | printed |
| Table 3, read-back ablation | `python analysis/paper_tables.py` | printed (uses `results_final/` and `results_readback/`) |
| Table 4, disaggregated | `python analysis/paper_tables.py --logs logs_final` | printed |
| Figures 2 and 3 | `python analysis/paper_tables.py` | `figs_readback/success_vs_effort.png`, `cost_vs_cw.png` |
| Per-condition significance tests | `evaluate.py` command above | `results_readback/policy_tests.csv` |
| Fitted estimator and r/e/c values (§3) | `python -m assistant_agent.train --attempts logs_final/fit_s*/attempts.jsonl --replays logs_final/fit_s*/replays.jsonl --out models/fit` | printed; also `results_readback/train_fit.txt` |

### Full pipeline from scratch (PACE, about 28 GPU-hours)

```bash
sbatch jobs/smoke_test.sbatch                                     # about 30 min, 6 checks

# 1. Fit phase: train goals, clean audio and MUSAN noise at 20/15/10/5 dB, save-point replays
for s in 0 1 2; do
  sbatch --export=ALL,PHASE=fit,N=50,SEEDS=$s,TAG=fit_s$s jobs/run_phase.sbatch
done

# 2. Train the estimator and the repair-outcome model (CPU, about 1 min)
python -m assistant_agent.train --attempts logs/fit_s*/attempts.jsonl \
       --replays logs/fit_s*/replays.jsonl --out models/fit

# 3. Eval phase: test goals, held-out music and side talk, all 12 policies
for s in 0 1 2; do for c in music:10 music:5 sidetalk:10 sidetalk:5; do
  t=eval_s${s}_${c/:/}
  sbatch --export=ALL,PHASE=eval,N=50,SEEDS=$s,MODELS=models/fit,TAG=$t,EXTRA="--conditions $c" jobs/run_phase.sbatch
done; done

# 4. Merge and evaluate
python -m assistant_agent.export logs/eval_s*_* --out logs/eval_all
cd error_scripts && python evaluate.py --turns ../logs/eval_all/eval_turns.jsonl --goals ../logs/eval_all/goals.json \
       --slots ../logs/eval_all/eval_slots.jsonl --out ../results && cd ..
python analysis/paper_tables.py --new results/per_dialogue.csv --logs logs
```

To get the no-read-back ablation, add `--no-spell-readback` to `EXTRA` in steps 1 and 3. `jobs/README.md` gives more detail on each step and on the knobs.

**Seeds.** Run seeds 0, 1 and 2 fix the goals, voices, can-type traits, noise segments and typos. Every policy sees the same (goal, seed) dialogue. The agent LLM decodes at temperature 0. The customer samples at temperature 0.7 with a fixed request seed (42), and the vLLM servers start with `--seed 42`. Small server-side non-determinism remains, which is why no-repair success differs by 0.5 points between the two runs.

**Prompts.** Every prompt is in the code, verbatim:
- `assistant_agent/prompts.py`: agent extraction, LLM self-estimate (RQ4), and logged action choice;
- `robot_customer/prompts.py`: the customer;
- `assistant_agent/repair.py`: the fixed repair templates.

Each run also writes the exact prompts it used to `<logdir>/agent_prompts.txt`.

## Data statement

| Source | Licence | Use |
|---|---|---|
| MultiWOZ 2.2 (Budzianowski et al., 2018; Zang et al., 2020) | MIT | goal annotations only; no dialogue text |
| MUSAN (Snyder et al., 2015) | Creative Commons (per file) | noise, music and speech for mixing |
| Kokoro-82M | Apache 2.0 | TTS, 8 voices |
| Whisper small.en | MIT | ASR |
| Qwen2.5-7B-Instruct | Apache 2.0 | customer |
| Llama-3.1-8B-Instruct | Llama 3.1 Community Licence | agent |

**Personal data.** All names, email addresses and phone numbers are synthetic, generated with the Faker library. No human subjects or real user data were involved, and generated audio is not redistributed.

## Compute

- **Hardware:** single NVIDIA H100 GPUs on PACE-ICE, with 8 CPU cores and 64 GB RAM per job, running one vLLM server each for the customer and the agent.
- **Run time:** a fit job takes about 3.3 h, and an eval job covering two conditions takes about 3 h. One full run is about 28 GPU-hours.
- **Total:** about 100 H100 GPU-hours, including both full runs, smoke tests and debugging. No paid API was used.

## Use of AI tools

The research design, system, experiments and analysis are the authors' own: we designed the study, built the pipeline, ran every fit and evaluation job on PACE-ICE, and interpreted the results. We used Claude (Anthropic) as a coding and writing assistant, to help write and debug parts of the code (for example the analysis and figure scripts and the spelled-value read-back), to suggest fixes when cluster jobs failed, and to help edit the README and the paper. All results come from our own runs and logs, and the authors checked every number and take full responsibility for the content.
