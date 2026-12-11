# Layer Substitution Analysis: planned for Fashion-MNIST with the paper's CNN

```mermaid
flowchart TD
    Start(["Receives the global model from the server"])
    Train["Trains it on the benign dataset to obtain a benign model, and on the poisoned dataset to obtain a poisoned model"]
    Baseline["Measure reference backdoor success rate (BSR) of the poisoned model"]
    Test["Test each layer separately: replace it in the poisoned model with its clean counterpart and measure the BSR drop"]
    Rank["Rank layers by largest BSR drop first"]
    Copy["Start from a copy of the clean model"]
    Substitution["Performs backward layer substitution in the order obntained earlier"]
    Increment["Incrementally copy the layer from the malicious model to the benign model"]
    Threshold{"Has the BSR reached the threshold fixed by the attacker?"}
    More{"Any ranked layers left?"}
    Confirm(["Record the subset that reached the threshold as BC-layers"])
    Unconfirmed(["Report that the threshold was not reached"])

    Start --> Train --> Baseline --> Test --> Rank --> Copy --> Substitution --> Increment --> Threshold
    Threshold -->|Yes| Confirm
    Threshold -->|No| More
    More -->|Yes| Increment
    More -->|No| Unconfirmed
```

**Fashion-MNIST CNN ([Table A-5, p. 14](https://proceedings.iclr.cc/paper_files/paper/2024/file/b03f3077d83096f73b24109ac1ce1788-Paper-Conference.pdf#page=14)):** 28×28×1 grayscale input → 3×3 conv (32 filters) + ReLU → 3×3 conv (64 filters) + ReLU → 2×2 max pooling → dropout (0.5) → dense (128) + ReLU → dropout (0.5) → dense (10 classes).
