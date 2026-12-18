# Warm boundary switch costs

Same source-mode prefix per pair. First-block wall includes switch in clean runs; split-only times are separate diagnostics. Destination algorithms differ, so switched-minus-stay is not a pure switch-cost estimate. No serving relief claim.

| Source mode | Destination | First block mean(ms) | Three blocks mean(ms) | Separate switch-only median(ms) | Valid cells |
|---|---|---:|---:|---:|---:|
| xpress_r4 | xpress_r4 | 51.246 | 153.578 | 0.011 | 16 |
| xpress_r4 | dspark_b7 | 52.284 | 156.139 | 0.178 | 16 |
| dspark_b7 | xpress_r4 | 51.535 | 153.935 | 0.223 | 16 |
| dspark_b7 | dspark_b7 | 51.777 | 155.492 | 0.011 | 16 |

Terminal cells skipped: 0. No claim that switching is free; first destination blocks may reconstruct drafter state.
