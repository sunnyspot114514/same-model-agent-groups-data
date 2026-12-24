# Single-Agent Family Baselines and Transcript Exposure Controls

| Family | Solo / No Exposure | Solo / Social Transcript | Homogeneous 3-Agent | Reading |
|--------|--------------------|--------------------------|---------------------|---------|
| Phi | `baseline` `H=1.421` | `solo_phi_exposed` `H=0.000` | `homo_phi` `H=1.394` | free Phi is exploratory, but a fixed cooperative transcript is already sufficient for full lock-in |
| Qwen | `solo_qwen` `H=0.000` | `solo_qwen_exposed` `H=0.000` | `homo_qwen` `H=0.000` | lock-in is a family prior, not something created by interaction |
| DeepSeek | `solo_ds` `H=0.863` | `solo_ds_exposed` `H=0.288` | `homo_ds` `H=1.116` | DeepSeek is locked in alone, but homogeneous interaction re-expands the policy support |
