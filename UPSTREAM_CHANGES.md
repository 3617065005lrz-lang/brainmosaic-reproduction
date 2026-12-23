# Changes to the official code

Upstream: https://github.com/Erikaqvq/BrainMosaic_ICLR26, commit `398ac25`.

The upstream repository has no licence file, so its code is **not** redistributed here.
`python src/model.py --setup` downloads it and applies three small fixes:

| File | Problem | Fix |
|---|---|---|
| `models/backbone.py` | `nn` is used but never imported, so the module cannot be loaded | Add `import torch.nn as nn` |
| `models/ModernTCN.py` | The FFN width is a float, which `nn.Conv1d` rejects | Convert it to `int` |
| `engine.py` | The total validation loss is always logged as 0, because `evaluate()` reads a `weight_dict` that the criterion does not have | Sum the loss terms, which are already weighted |

The third fix only affects logging. It does not change training, checkpoint selection, UMA or MUS.
All three fixes were in place before the 50-epoch run reported in the README.

Loss terms named `*_unscaled` in the upstream logs already include their loss weights.
