# Thai News Relation Extraction

This repository contains a framework for performing Relation Extraction (RE) on Thai news texts. It utilizes role-aware sequence classification using HuggingFace's Transformers library, specifically tailored for Thai language models such as `wangchanberta-base-att-spm-uncased`.

## Project Structure

- **`dataset_role/`**: Contains the dataset files formatted in JSON Lines (`.jsonl`).
  - `train_role.jsonl`: Training data.
  - `valid_role.jsonl`: Validation data.
  - `test_role.jsonl`: Testing data.
  - `rel2id.json`: Mapping from relation labels to numerical IDs.
- **`scripts/`**: Contains Python scripts for training and inference.
  - `train_re_role_stage1.py`: Stage 1 training script.
  - `train_re_role_stage2.py`: Stage 2 training script.
  - `train_re_role_stage3.py`: Stage 3 training script.
  - `news_infer_rules.py`: Script for performing inference using rule-based enhancements.
  - `rules_thai_re.py`: Defines the Thai relation extraction rules applied during inference.
  - `thresholds.json`: Configuration for thresholds used during inference.
- **`outputs/`** & **`ckpt1-2/`**: Directories for storing model checkpoints and final outputs.
- **Figures**: `Dataset Statistics.png`, `results.png`, and `resultsTest.png` provide visualizations of the data distribution and model performance.

## Prerequisites

- Python 3.x
- PyTorch
- HuggingFace `transformers` and `datasets`
- `scikit-learn`
- `numpy`

You can install the required packages using `pip`:

```bash
pip install torch transformers datasets scikit-learn numpy
```

## Training

The training process is divided into multiple stages. You can run the training scripts located in the `scripts/` directory.

Example of running Stage 1:

```bash
python scripts/train_re_role_stage1.py --data_dir dataset_role --output_dir outputs/stage1
```
*(Check the script arguments for more options such as `--model_name`, `--epochs`, `--batch`, etc.)*

## Inference

To run inference on new data using the trained model and defined rules:

```bash
python scripts/news_infer_rules.py
```

## Evaluation and Results

Visualizations for the dataset statistics and the results (evaluation metrics) on the validation and test sets:

### Dataset Statistics
![Dataset Statistics](Dataset%20Statistics.png)

### Results on Validation Set (Run in Google Colab)
![Validation Results](results.png)

### Results on Test Set
![Test Results](resultsTest.png)

## Model

By default, the training scripts are configured to use [`airesearch/wangchanberta-base-att-spm-uncased`](https://huggingface.co/airesearch/wangchanberta-base-att-spm-uncased), a pre-trained RoBERTa model for the Thai language.

## License

*(Add appropriate license information here)*
