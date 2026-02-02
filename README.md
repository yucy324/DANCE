# **DANCE: Dynamic Representative Caching with Cyclic Retrieval for Test-time Adaptation of Graph Multi-modal Models**

This repository contains the implementation of **DANCE** (Dynamic Representative Caching with Cyclic Retrieval for Test-time Adaptation of Graph Multi-modal Models), a test-time adaptation method for text-attributed graphs.

## Requirements

- Python 3.11
- PyTorch 2.1.0+cu118
- PyTorch Geometric
- transformers

Install dependencies:

```bash
pip install torch torch_geometric transformers pyyaml tqdm
```

## Project Structure

```
DANCE/
├── main.py                 # Main entry point
├── gen_target_subg.py      # Generate target subgraphs
├── configs/                # Dataset configurations
├── checkpoints/            # Pre-trained model weights
├── data/                   # Data loading utilities
├── models/                 # Model definitions
├── processed_data/         # Preprocessed datasets
├── target_data/            # Generated subgraphs
└── utils/                  # Core utilities
```

## Quick Start

### Step 1: Prepare Checkpoint

Download the pre-trained GraphCLIP checkpoint and place it in `checkpoints/` directory.

See `checkpoints/README.md` for details.

### Step 2: Generate Target Subgraphs

```bash
python gen_target_subg.py --target_data cora
```

This will generate subgraphs and save them to `target_data/`.

### Step 3: Run Test-Time Adaptation

```bash
python main.py --target_data cora
```

Results will be saved to `logs/` directory.


## Datasets

Due to space limitations, we only include the **Cora** dataset in this repository.

The framework supports additional datasets with the same preprocessing pipeline.


