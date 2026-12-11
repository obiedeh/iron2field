| Algorithm | Seed | Delivered, m^3/episode | Violation episodes | Truck contacts/episode | Spill / delivered | Gate |
|---|---|---|---|---|---|---|
| ppo | 0 | 0.000 | 0.2 % | 0.000 | n/a | passes |
| ppo | 1 | 0.000 | 0.3 % | 0.000 | n/a | passes |
| ppo | 2 | 3.983 | 0.3 % | 0.000 | 1.2 % | passes |
| sac | 0 | 8.388 | 1.1 % | 0.000 | 1.5 % | fails |
| sac | 1 | 8.414 | 0.5 % | 0.000 | 1.8 % | passes |
| sac | 2 | 8.283 | 0.3 % | 0.000 | 1.5 % | passes |

- ppo against the scripted reference (2.907 m^3, rules v3): does not beat the reference.
- sac against the scripted reference (2.907 m^3, rules v3): does not beat the reference.
- Head to head: no difference shown at n = 3 (two-sided exact p = 0.10 for a sweep).
