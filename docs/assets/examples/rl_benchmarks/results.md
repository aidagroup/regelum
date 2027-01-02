| Benchmark | Algorithm | Ticks | Episodes | Return, first 10 | Return, last 10 | Success, last 10 | Wall time, s | Ticks per second | Return, last 50 | Success, last 50 | Eval goal rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pendulum | TD3 (tuned) | 200,000 | 637 | -4877.0 | -215.0 | 1.0 | 1862 | 107 | -276.1 | 1.00 | 1.00 |
| Pendulum | SAC | 1,500,000 | 14464 | -4318.0 | -316.5 | 1.0 | 14506 | 103 | -306.0 | 1.00 | 1.00 |
| Pendulum | PPO (tuned) | 1,000,000 | 5812 | -4305.5 | -270.4 | 1.0 | 1549 | 646 | -291.4 | 1.00 | 1.00 |
| Pendulum | CALF | 1,500,000 | 6522 | -1156.5 | -251.0 | 1.0 | 17778 | 84 | -452.2 | 1.00 | 1.00 |
| Pendulum | Nominal policy (500 episodes) | - | 500 | - | - | - | - | - | -726.0 | 1.00 | 1.00 |
| Cart-pole | TD3 | 1,500,000 | 7220 | -11867.4 | -138.5 | 1.0 | 16607 | 90 | -157.5 | 1.00 | 0.98 |
| Cart-pole | SAC (tuned) | 200,000 | 809 | -9614.6 | -184.3 | 1.0 | 3397 | 59 | -165.8 | 1.00 | 1.00 |
| Cart-pole | PPO (tuned) | 1,000,000 | 3398 | -16260.9 | -185.4 | 1.0 | 1294 | 773 | -221.1 | 0.98 | 0.70 |
| Cart-pole | CALF | 1,500,000 | 13723 | -524.5 | -130.6 | 1.0 | 17476 | 86 | -161.9 | 1.00 | 1.00 |
| Cart-pole | Nominal policy (500 episodes) | - | 500 | - | - | - | - | - | -376.9 | 1.00 | 1.00 |
| Two tanks | TD3 | 1,500,000 | 3239 | -75.6 | -19.1 | 1.0 | 17673 | 85 | -20.7 | 0.98 | 1.00 |
| Two tanks | SAC | 1,500,000 | 3806 | -75.6 | -26.1 | 1.0 | 14596 | 103 | -25.2 | 1.00 | 1.00 |
| Two tanks | PPO | 5,000,000 | 13114 | -74.5 | -19.9 | 1.0 | 6106 | 819 | -18.4 | 1.00 | 1.00 |
| Two tanks | CALF | 1,500,000 | 3863 | -28.8 | -21.1 | 1.0 | 17788 | 84 | -20.1 | 1.00 | 1.00 |
| Two tanks | Nominal policy (500 episodes) | - | 500 | - | - | - | - | - | -37.2 | 1.00 | 1.00 |
| Three-wheeled robot | TD3 | 1,500,000 | 3362 | -456.4 | 0.2 | 0.7 | 18522 | 81 | 9.3 | 0.86 | 0.90 |
| Three-wheeled robot | SAC (tuned) | 400,000 | 1165 | -366.6 | 21.6 | 1.0 | 8097 | 49 | 12.7 | 0.92 | 0.84 |
| Three-wheeled robot | PPO | 5,000,000 | 27285 | -426.6 | 20.3 | 1.0 | 6368 | 785 | 18.7 | 1.00 | 1.00 |
| Three-wheeled robot | CALF | 1,500,000 | 10066 | -107.5 | 20.3 | 1.0 | 17080 | 88 | 22.6 | 1.00 | 1.00 |
| Three-wheeled robot | Nominal policy (500 episodes) | - | 500 | - | - | - | - | - | -39.9 | 1.00 | 1.00 |
| Omnibot | TD3 | 1,500,000 | 4416 | -2028.4 | -20.3 | 1.0 | 19660 | 76 | -24.9 | 1.00 | 1.00 |
| Omnibot | SAC (tuned) | 100,000 | 353 | -923.7 | -34.9 | 1.0 | 1914 | 52 | -25.5 | 1.00 | 0.64 |
| Omnibot | PPO (tuned) | 300,000 | 1360 | -2542.4 | -16.2 | 1.0 | 397 | 756 | -26.5 | 1.00 | 1.00 |
| Omnibot | CALF | 1,500,000 | 3345 | -214.7 | -40.4 | 1.0 | 18710 | 80 | -30.3 | 1.00 | 1.00 |
| Omnibot | Nominal policy (500 episodes) | - | 500 | - | - | - | - | - | -102.4 | 1.00 | 1.00 |
| Lunar lander | TD3 | 1,500,000 | 5881 | -548.6 | -86.6 | 1.0 | 18247 | 82 | -82.9 | 1.00 | 0.98 |
| Lunar lander | SAC | 1,500,000 | 3731 | -548.6 | -108.5 | 1.0 | 15292 | 98 | -122.7 | 1.00 | 1.00 |
| Lunar lander | PPO | 5,000,000 | 32721 | -615.1 | -66.3 | 1.0 | 7395 | 676 | -55.3 | 1.00 | 1.00 |
| Lunar lander | CALF | 1,500,000 | 5321 | -142.2 | -133.9 | 1.0 | 18692 | 80 | -113.4 | 1.00 | 1.00 |
| Lunar lander | Nominal policy (500 episodes) | - | 500 | - | - | - | - | - | -162.9 | 1.00 | 1.00 |
| Underwater vehicle | TD3 | 1,500,000 | 3181 | -7137.2 | -596.8 | 1.0 | 16952 | 88 | -597.2 | 1.00 | 0.96 |
| Underwater vehicle | SAC | 1,500,000 | 2941 | -6467.6 | -486.0 | 1.0 | 14962 | 100 | -530.3 | 1.00 | 1.00 |
| Underwater vehicle | PPO | 5,000,000 | 15964 | -7501.6 | -529.3 | 1.0 | 5665 | 883 | -669.1 | 0.98 | 1.00 |
| Underwater vehicle | CALF | 1,500,000 | 3360 | -2857.0 | -479.0 | 1.0 | 17560 | 85 | -513.9 | 1.00 | 1.00 |
| Underwater vehicle | Nominal policy (500 episodes) | - | 500 | - | - | - | - | - | -1164.3 | 1.00 | 1.00 |

Return, last 50 and goal-reaching evaluations follow the paper metrics: the evaluation goal rate is the 50-episode check of the frozen learner at the last checkpoint (without exploration noise and without truncation at the training episode length, 10x longer episodes); the CALF checks apply the decision rule with the frozen critic. Nominal policy rows are the deterministic nominal policy alone over 500 fresh episodes of training length (seeds 12345..12844). Runs marked (tuned) use settings tuned for that benchmark instead of the paper settings.
