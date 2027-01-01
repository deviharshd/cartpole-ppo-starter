# CartPole PPO Starter

This repository trains and evaluates a Proximal Policy Optimization (PPO)
agent on the classic **CartPole-v1** environment using
**Stable-Baselines3** and **Gymnasium**. It also produces a simple
learning-curve plot and optional rollout videos.

CartPole frame:

![CartPole environment](images/cartpole_env.png)

---

## Project layout

- `cartpole/`
  - `cartpole_ppo_train.py` – train PPO on CartPole-v1.
  - `cartpole_ppo_infer.py` – run the trained policy and render episodes.
  - `cartpole_ppo.ipynb` – notebook version of the training/evaluation workflow.
  - `cartpole_eval.py` – basic evaluation summary.
  - `cartpole_eval_robust.py` – reproducible multi-episode evaluation with confidence interval and CSV output.
  - `cartpole_record_video.py` – record episodes to `.mp4` files.
- `notes/` – reinforcement-learning notes and experiment template.
- `images/` – environment and training-curve images.

---

## Setup

From the project root:

```bash
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
# Windows: .venv\\Scripts\\activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Training

```bash
python cartpole/cartpole_ppo_train.py --timesteps 200000
```

Useful options include `--timesteps`, `--seed`, `--model-name`,
`--learning-rate`, and `--batch-size`.

The default checkpoint is saved at
`cartpole/models/cartpole_ppo_model.zip`.

---

## Evaluation

Basic evaluation:

```bash
python cartpole/cartpole_eval.py --episodes 20
```

### Robust, reproducible evaluation

The robust evaluator runs independent episodes with a deterministic sequence
of environment reset seeds. It reports mean, sample standard deviation,
minimum, maximum, median, the percentage of episodes reaching the CartPole-v1
benchmark threshold (475), and a 95% normal-approximation confidence interval
for the mean return.

```bash
python cartpole/cartpole_eval_robust.py --episodes 100 --seed 42
```

Save per-episode results for later analysis:

```bash
python cartpole/cartpole_eval_robust.py --episodes 100 --seed 42 --csv results/cartpole_eval.csv
```

Watch the evaluation:

```bash
python cartpole/cartpole_eval_robust.py --episodes 10 --render
```

Use the same model and seed to reproduce the same evaluation episode
initializations. The confidence interval is a descriptive normal
approximation; it does not establish performance across different training
seeds or environment versions.

---

## Running the agent

```bash
python cartpole/cartpole_ppo_infer.py --episodes 5
```

---

## Recording videos

```bash
python cartpole/cartpole_record_video.py --episodes 3
```

Videos are written to `videos/cartpole/`.

---

## Notes

See `notes/rl_basics.md`, `notes/ppo_explained.md`, and
`notes/experiment_template.md` for background and experiment logging.
