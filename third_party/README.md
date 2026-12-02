# Third-party models

Clones live here and are **not** committed (see `.gitignore`). To fetch all of
them on a Windows machine with internet access (git, python and tar needed):

```powershell
cd ORP_release\third_party
powershell -ExecutionPolicy Bypass -File .\fetch_third_party.ps1   # writes fetch_log.txt
```
Each model is
scored through `orp2/adapters` and must pass its clean-R@1 gate
(`configs/v2/models.yaml`) before any ORP number is used.

| Model | Clone into | Weights (place as) | Adapter status |
|---|---|---|---|
| RDE (CVPR 2024) | `third_party/RDE` ← https://github.com/QinYang79/RDE | Hugging Face `Yangsss/RDE` → `RDE_weights_and_logs.tar` (6.41 GB, "0 % noise"); extract so that `third_party/RDE/weights/CUHK-PEDES/{configs.yaml,best.pth}` exist (and ICFG-PEDES, RSTPReid if included) | unverified (`build_rde`) |
| TBPS-CLIP (AAAI 2024) | `third_party/TBPS-CLIP` ← https://github.com/Flame-Chasers/TBPS-CLIP | README table: full and simplified ViT-B/16 for CUHK / ICFG / RSTP → `third_party/TBPS-CLIP/checkpoints/<dataset>/` | pending |
| RaSa (IJCAI 2023) | `third_party/RaSa` ← https://github.com/Flame-Chasers/RaSa | README: "Model for CUHK-PEDES / ICFG-PEDES / RSTPReid" + ALBEF base → `third_party/RaSa/checkpoints/` | pending |
| APTM (ACM MM 2023, optional) | `third_party/APTM` ← https://github.com/Shuyu-XJTU/APTM | README "Models and Weights" (content not described; check first) | not planned |
| ICL (CVPR 2025, optional) | — | no released weights (README: "coming soon"); only by retraining RDE with `RDA_data.zip` | not planned |
| IRRA (CVPR 2023) | already at `../IRRA` (sibling of this repo) | `../IRRA/logs/<dataset>/{configs.yaml,best.pth}` | verified (KSC) |

After cloning, tell the maintainer (or run `python -m orp2.cli.score --model <name> --benchmark cuhk ...`):
the TBPS-CLIP and RaSa builders in `orp2/adapters/factories.py` are written
against the actual repository code, then gated.

Notes:
* RDE's README warns that fixing its issue 8 lowers results in noisy settings;
  record the commit you cloned (`git -C third_party/RDE rev-parse HEAD`) in the
  paper's reproducibility section.
* Keep every clone's own environment requirements in mind; the adapters import
  model code only (no training code) and run in this repo's environment.

## C1 in RDE's own training code (E6, RDE host)

Plan (finalised after reading the clone):

1. Import `orp2.losses.hardest_positive_loss` in RDE's objective module.
2. In the training step, after RDE's own losses, add
   `w * hardest_positive_loss(sims, pids, pids, tau, margin)` computed on the
   BGE similarity matrix of the batch (the same matrix RDE's TAL loss uses), with
   RDE's identity-aware sampler set to P identities × K = 4 images.
3. Control arm `RDE_ctrl_s*`: the same patched code with `w = 0` and the same
   sampler, so the arms differ by exactly the C1 term.
4. Start both arms from the released CUHK-PEDES weights, fine-tune 10 epochs,
   seeds 0/1/2; outputs to `runs/RDE_{ctrl,C1}_s<seed>/` (scored via
   `models.yaml`).
