| Algorithm | Seed | Delivered, m^3/episode | Violation episodes | Truck contacts/episode | Spill / delivered | Gate |
|---|---|---|---|---|---|---|
| ppo | 3 | 3.983 | 0.0 % | 0.000 | 0.6 % | passes |
| ppo | 4 | 3.844 | 0.0 % | 0.000 | 0.5 % | passes |
| ppo | 5 | 0.000 | 0.0 % | 0.000 | n/a | passes |
| sac | 3 | 8.725 | 0.0 % | 0.000 | 1.6 % | passes |
| sac | 4 | 8.759 | 0.0 % | 0.000 | 1.6 % | passes |
| sac | 5 | 8.736 | 0.0 % | 0.000 | 1.6 % | passes |

- ppo against the scripted reference (2.907 m^3, rules v3): does not beat the reference.
- sac against the scripted reference (2.907 m^3, rules v3): beats the reference.
- Head to head: sac better (two-sided exact p = 0.10 for a sweep).
