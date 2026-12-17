# MFCSCN-LPPO implementation acceptance

This directory contains implementation checks only. No formal1500-episode run or formal100-scene result was produced.

- 15/15 behavioral tests passed (unittest.log).
- Stay:200 physical steps exactly match the existing Static runner and all established business metrics.
- Original physical/matcher/KPI source hashes remain unchanged.
- LightGBM trained100 trees on6 short training scenes, disjoint4 fit /2 holdout scenes;1170 causal sample rows.
- PPO:3 episodes ×40 steps,2 updates; genuine LightGBM inference in the loop.
- Interrupted after episode2 with16 pending transitions; resumed checkpoint is bitwise identical to continuous training, including optimizer and RNG states.
- Training, update and validation CSVs match exactly except elapsed runtime.
- GPU: default2048-transition /10-epoch /batch64 update passed on RTX4090; finite loss and parameter updates.
- Evaluation entry passed seeds4100,4101 at40 steps; formal evaluator rejected this short-horizon checkpoint.

The6-scene predictor is an acceptance model. It is not the formal predictor; holdout MAE does not outperform persistence in this small sample. No performance claim is made.
Formal work still requires1500 full scenes for prediction data, frozen predictor fitting, then1500 PPO episodes and100 fixed tests.

See audit.json, gpu_ppo.json, forecast_data/, forecaster/, continuous/, resumed/, fixed_scene_smoke/.
