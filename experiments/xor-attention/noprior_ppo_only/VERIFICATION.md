# 2026-10-28 启动前验收

- 五项CPU测试通过（17.747秒）：默认配置/初始化参数一致、仅四项统计屏蔽、
  完整200步reward及GAE一致、纯PPO梯度与回放、实际训练入口保存/续训及200步Actor-only推理一致。
- Actor21668、Critic82721参数，与原noprior Utility相同；相同种子初始化逐参数严格一致。
- 无dropout；历史noprior Geometry/Utility保存的训练源码指纹全部保持一致。
- 实际入口GPU短跑：seed42、两轮各200步、1 PPO epoch、2轮/update、eval_count1。
  短跑只写入`/tmp/xor-attention-noprior-ppo-gpu-vdWehT/run`，不用于正式训练初始化。
- GPU样本2486；更新前logprob最大误差1.1920928955078125e-6。
- 峰值allocated661.1631MiB、reserved766MiB；这是短跑实测，不声称为完整8轮更新的精确峰值。
- auxiliary_loss=0、auxiliary_coefficient=0、auxiliary_observed=0。
- Actor total loss=-0.0143763473，PPO loss=0.0005385993，entropy=1.4914947238，
  满足total=PPO−0.01×entropy。独立Critic使用原0.5×MSE。
- GPU checkpoint包含独立模型版本、四项统计屏蔽schema、episode2及0辅助系数；可严格读取。
- 正式训练恢复默认：1500轮、200步、8轮/update、5 epochs、batch512/micro128、16验证场景。
  保留原共享全局图存储、追加日志、每10次update清理CUDA缓存及六幅曲线。
