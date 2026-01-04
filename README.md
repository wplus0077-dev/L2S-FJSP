# L2S-FJSP

This repository is the official implementation of the paper "Learning Memory-Enhanced Improvement Heuristics for Flexible Job Shop Scheduling". NeurIPS, 2025.

## Quick Start

### Requirements

```bash
numpy==1.22.0
scipy==1.10.1
pandas==0.25.3
matplotlib==3.4.3
networkx==3.1
torch==1.7.1+cu110
torch-geometric==1.7.2
torch-scatter==2.0.6
torch-sparse==0.6.9
tqdm==4.66.5
ortools==9.3.10497
gym==0.13.0
networkx==3.1
```

### Introduction

- **data**: Saves the instance files including synthetic datas and benchmarks.
- **checkpoints**: Saves the trained models.
- **src**: Contains the source code for the environment and models.
- **conventional_baselines.py**: Script for running handcrafted-rules method (BI, FI, GD).
- **parameters.py**: Defines parameter settings.
- **test.py**: Used for evaluating the trained models.
- **train.py**: Used for training the model.
- **ortools_solver.py**: Used for solving instances using Google OR-Tools.

### Usage
To train the model, adjust hyper-parameters in `parameters.py`, then run:
```bash
python train.py
```

To evaluate the trained model under different settings (e.g., datasets or initialization strategies), run:
```bash
python test.py
```

To run conventional baselines (BI, FI, GD), specify different rule settings via `rules_baseline_type`, then run:
```bash
python conventional_baselines.py
```

## Reference
We sincerely acknowledge the following open-source repositories for their valuable codebases and insights that inspired and supported this work.
- https://github.com/zcaicaros/L2D
- https://github.com/songwenas12/fjsp-drl/
- https://github.com/wrqccc/FJSP-DRL
- https://github.com/TheLeprechaun25/MARCO
- https://github.com/google/or-tools

