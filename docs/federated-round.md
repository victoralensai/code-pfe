# FedAvg: implemented on PathMNIST

```mermaid
flowchart TD
    Start(["Initialize the global model and client partitions at round 0"])
    Evaluate["Evaluate the global model on the clean test set"]
    Log["Log test accuracy and loss"]
    More{"More training rounds?"}
    Local["Every client trains a copy of the same global model on its own data"]
    Average["Average local model weights in proportion to each client's training set size"]
    Update["Load the averaged weights into the global model"]
    Done(["Save the final global model"])

    Start --> Evaluate --> Log --> More
    More -->|Yes| Local --> Average --> Update --> Evaluate
    More -->|No| Done
```
