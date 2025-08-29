# Activation-Aware Weight Quantization (AWQ)

This project demonstrates Activation-Aware Weight Quantization (AWQ), a technique to quantize Large Language Models (LLMs) to 4-bit weight-only representation, making them more efficient for inference. This code is a refactoring of a Jupyter notebook originally run on Amazon SageMaker.

## Introduction

Large language models (LLMs) have shown excellent performance on various tasks, but their large model size increases hardware requirements for serving (memory) and slows down token generation (memory bandwidth). While LLM sizes and computation are growing exponentially, memory bandwidth is increasing much more slowly, creating a bottleneck. This project explores AWQ to reduce the memory footprint of LLMs and accelerate inference.

The key idea behind AWQ is that weights are not equally important. Specifically, there is a small fraction of salient weights that are crucial for the LLM’s performance. AWQ finds these salient weights and protects them from quantization errors by applying a scaling factor, rather than keeping them in a higher precision format which would complicate hardware implementation.

## Project Structure

```
.
├── src/
│   ├── __init__.py
│   ├── quantization.py   # Core AWQ and quantization functions
│   ├── evaluation.py     # Perplexity evaluation and feature collection
│   ├── dataset.py        # Calibration dataset loading
│   └── utils.py          # Utility functions (e.g., model size calculation)
├── main.py               # Main script to run experiments
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd finetuning-awq
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

The `main.py` script is the entry point for running all experiments from the original notebook.

### Evaluate the base FP32 model
```bash
python main.py --quant_method fp32
```

### Evaluate basic 3-bit weight-only quantization
```bash
python main.py --quant_method basic --w_bit 3 --q_group_size 128
```

### Evaluate AWQ with salient weights kept in FP16 (for comparison)
This method protects the top 1% of salient weights by keeping them in FP16.
```bash
python main.py --quant_method salient_fp16 --w_bit 3 --q_group_size 128
```

### Evaluate with randomly selected weights kept in FP16 (ablation)
```bash
python main.py --quant_method random_fp16 --w_bit 3 --q_group_size 128
```

### Evaluate AWQ with scaling
This is the core AWQ method, where salient weights are scaled before quantization.
```bash
python main.py --quant_method scaleup --w_bit 3 --q_group_size 128 --scale_factor 2.0
```

### Run ablation study on different scale factors
This will test scale factors of 1, 2, 3, and 4.
```bash
python main.py --quant_method scaleup_ablation --w_bit 3 --q_group_size 128
```

## Performance Analysis and Takeaways

### Salient Feature Importance

The experiments demonstrate that salient feature dimensions are critical for model performance.
- **Basic Quantization**: Perplexity increases dramatically (e.g., to ~121).
- **Random Protection**: Protecting 1% of random weights does not improve perplexity, which remains high.
- **Salient Protection**: Protecting 1% of the most salient weights (identified by activation scales) significantly reduces perplexity (e.g., to ~17), showing their importance.

This is because the model's performance is disproportionately affected by the quantization error of a small subset of weights. These weights correspond to feature dimensions with consistently large activation magnitudes.

### AWQ Scaling

AWQ protects these important weights not by using mixed-precision, but by scaling them up before quantization and scaling them down afterward. This reduces the relative quantization error for these weights.

An ablation study on the scaling factor shows that perplexity first decreases and then increases as the factor grows.
- **Factor 1**: No scaling, high perplexity.
- **Factor 2**: Optimal performance, lowest perplexity (~18.9).
- **Factor 3, 4**: Perplexity starts to increase again.

This happens because while a larger scaling factor reduces quantization error for the scaled weights, it can also push the values in the quantization group to a new maximum. This changes the quantization range (`delta`) for the entire group, potentially increasing the error for other weights in the same group. An optimal scaling factor balances the protection of salient weights with the overall quantization error of the group.
