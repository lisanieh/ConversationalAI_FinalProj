# Running the Full Pipeline on PACE-ICE

Run all commands from the repo root on the login node.

## 1. Setup (once)

```bash
cd ~/scratch/ConversationalAI_FinalProj
module load anaconda3
bash jobs/setup_env.sh                 # env in ~/scratch/envs/u2r, downloads models (needs `hf auth login`)
ln -s ~/scratch/musan datasets/musan   # MUSAN noise corpus
mkdir -p logs
```

Activate the environment in every new shell:

```bash
module load anaconda3 && eval "$(conda shell.bash hook)" && conda activate ~/scratch/envs/u2r
```

## 2. Smoke test (about 20 min)

```bash
sbatch jobs/smoke_test.sbatch
tail -50 logs/smoke-<jobid>.out        # all 6 steps should pass
```

## 3. Fit phase (3 jobs, about 3.5 h each)

```bash
for s in 0 1 2; do
  sbatch --export=ALL,PHASE=fit,N=50,SEEDS=$s,TAG=fit_s$s jobs/run_phase.sbatch
done
wc -l logs/fit_s*/dialogues.jsonl      # when done: 250 each
```

## 4. Train the estimator (about 1 min, login node)

```bash
python -m assistant_agent.train \
  --attempts logs/fit_s*/attempts.jsonl --replays logs/fit_s*/replays.jsonl \
  --calibration temperature --out models/fit
```

## 5. Eval phase (12 jobs, about 1.5 h each)

```bash
for s in 0 1 2; do
  for c in music:10 music:5 sidetalk:10 sidetalk:5; do
    t=eval_s${s}_${c/:/}
    EXTRA="--conditions $c" sbatch --export=ALL,PHASE=eval,N=50,SEEDS=$s,MODELS=models/fit,TAG=$t \
      --job-name=$t jobs/run_phase.sbatch
  done
done
wc -l logs/eval_s*_*/dialogues.jsonl   # when done: 500 each
```

## 6. Merge and evaluate

```bash
python -m assistant_agent.export logs/eval_s*_* --out logs/eval_all
cd error_scripts
python evaluate.py --runs ../logs/eval_s*_* \
                   --slots ../logs/eval_all/eval_slots.jsonl --out ../results
cd ..
```

`--runs` reads the per-dialogue scores run_agent already computed (`dialogues.jsonl`) for the
policy table. `--slots` gives the estimator and error-type metrics. Don't use the old
`--turns/--goals` options: they re-derive task success with a stricter normalizer and undercount it.

The main tables are `results/episode_summary.csv` (policies, per condition and pooled `ALL`),
`policy_tests.csv` (U2R vs. each baseline, Holm-corrected), `estimate_error.csv` (calibration),
and `mistake_types.csv` (error types).
