# Notes for Claude sessions

## Kaggle TPU sessions (`kaggle/job.py push ... --accel tpu`)

- `kaggle/job.py` needs `KAGGLE_USERNAME=thomasgirolami`.
- After submitting a TPU session, keep checking its status for 24 hours. If it has not
  launched (still QUEUED) after 24 hours, tell the user.
- Kaggle allows one batch TPU session at a time; a queued session blocks new TPU pushes.
- TPU use is capped at 18 h/week. Always set `--budget` and `--step-timeout`.
