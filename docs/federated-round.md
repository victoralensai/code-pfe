# FedAvg: implemented on PathMNIST

```mermaid
flowchart TD
    Start(["Initialize the global model in the server and client partitions at round 0"])
    Evaluate["Evaluate the global model on the clean test set"]
    Log["Log test accuracy and loss"]
    More{"More training rounds?"}
    Local["Every client trains a copy of the same global model on its own data"]
    Average["Each client sends the weights from the training to the server"]
    Update["The server does a weighted average of the weights received on the size of each samples used by the clients"]
    Done(["Save the final global model"])

    Start --> Evaluate --> Log --> More
    More -->|Yes| Local --> Average --> Update --> Evaluate
    More -->|No| Done
```
