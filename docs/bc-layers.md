# Layer Substitution Analysis: planned for Fashion-MNIST with the paper's CNN

```mermaid
flowchart TD
    Start(["Load clean and backdoored reference checkpoints of the same CNN"])
    Baseline["Measure reference backdoor success rate (BSR) on the triggered local validation set"]
    Test["Test each layer separately: replace it in the backdoored model with its clean counterpart and measure the BSR drop"]
    Rank["Rank layers by largest BSR drop first"]
    Copy["Start from a copy of the clean model"]
    Transfer["Copy the next ranked layer from the backdoored model, keeping earlier replacements"]
    Measure["Measure BSR on the same local validation set"]
    Threshold{"At least 95% of the backdoored reference BSR?"}
    More{"Any ranked layers left?"}
    Confirm(["Record the subset that reached the threshold"])
    Unconfirmed(["Report that the threshold was not reached"])

    Start --> Baseline --> Test --> Rank --> Copy --> Transfer --> Measure --> Threshold
    Threshold -->|Yes| Confirm
    Threshold -->|No| More
    More -->|Yes| Transfer
    More -->|No| Unconfirmed
```

**Fashion-MNIST CNN ([Table A-5, p. 14](https://proceedings.iclr.cc/paper_files/paper/2024/file/b03f3077d83096f73b24109ac1ce1788-Paper-Conference.pdf#page=14)):** 28×28×1 grayscale input → 3×3 conv (32 filters) + ReLU → 3×3 conv (64 filters) + ReLU → 2×2 max pooling → dropout (0.5) → dense (128) + ReLU → dropout (0.5) → dense (10 classes).
