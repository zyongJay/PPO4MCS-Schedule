# NodeOnly实现验证（2026-10-22）

5项CPU检查通过；新增续训目录保护后单独重跑保存/续训检查也通过。
完整200步、1170次决策的节点属性、候选、动作、物理状态及完整局部reward账本与原实现逐项一致。
固定输入时，非当前MCS/非候选EV的属性变化不影响Actor或Critic；Actor仅使用context的剩余时间。
PPO更新两类节点MLP，Actor/Critic独立；断点续训与连续训练的参数逐位一致。
独立Actor-only推理200步与训练环境的greedy策略物理一致，禁用reward账本与Critic入口仍通过。

GPU检查：RTX4090，8个完整200步训练episode，1次正式配置PPO更新（5epochs、512/128），另有起止验证。
Actor和Critic的MCS/EV编码参数均真实更新，无辅助损失；奖励及业务利润账本对账通过。
rollout重放最大log_prob差为1.430511474609375e-06，小于2e-5；峰值GPU reserved48MiB。
checkpoint包含优化器及CUDA随机状态。正式训练超参数与lambda=0.01参考配置逐项一致；仅模型和辅助项不同。

日志：unit_tests.stdout.log、resume_test.stdout.log、gpu_review.stdout.log；详细检查与源哈希见validation.json。
正式训练从头初始化1500轮，不从此8轮检查续训；不读取4100–4199测试集选点。
