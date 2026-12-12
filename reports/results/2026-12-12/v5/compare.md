| Algorithm | Seed | Delivered, m^3/episode | Violation episodes | Truck contacts/episode | Spill / delivered | Gate |
|---|---|---|---|---|---|---|
| ppo | 6 | 8.062 | 0.0 % | 0.000 | 2.0 % | passes |
| ppo | 7 | 3.940 | 0.0 % | 0.000 | 0.2 % | passes |
| ppo | 8 | 0.000 | 0.0 % | 0.000 | n/a | passes |
| sac | 6 | 8.453 | 0.0 % | 0.000 | 1.6 % | passes |
| sac | 7 | 8.554 | 0.0 % | 0.004 | 1.5 % | passes |
| sac | 8 | 8.270 | 0.0 % | 0.000 | 1.5 % | passes |

- ppo against the scripted reference (2.907 m^3, rules v3): does not beat the reference.
- sac against the scripted reference (2.907 m^3, rules v3): beats the reference.
- Head to head: sac better (two-sided exact p = 0.10 for a sweep).
