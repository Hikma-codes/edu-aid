# English-to-Twi, Ewe and Ga Machine Translation for Educational Text

Capstone project, BSc Software Engineering (Machine Learning), African Leadership University.
Author: Hikma Hamza · Supervisor: Elvira Immaculate Khwatenge

## About

This project tests whether fine-tuning a multilingual translation model (NLLB-200-distilled-600M) improves the translation of short English school text (vocabulary, instructions and questions) into Twi, Ewe and Ga. The fine-tuned model is compared with simple baselines: copy-source, TF-IDF retrieval and zero-shot NLLB-200.

This repository currently contains the **pilot experiment**: data preparation plus the two simple baselines. Fine-tuning code, the educational test set and the prototype will be added as the project progresses.

## Data

The data are the public GhanaNLP parallel corpora from Hugging Face (https://huggingface.co/Ghana-NLP). After cleaning (removing empty rows and duplicates), the pair counts are:

| Language | Sentence pairs |
|----------|----------------|
| Twi      | 10,096         |
| Ewe      | 3,460          |
| Ga       | 8,126          |

The data are used under GhanaNLP's licence terms: attribution, non-commercial use only, share-alike. The data files are not stored in this repository. `prepare_data.py` downloads them.

## How to run

Requires Python 3.10 or later.

```bash
pip install pandas scikit-learn sacrebleu
mkdir results
python prepare_data.py      # downloads and cleans the data into data/
python pilot_baselines.py   # runs the baselines; saves results/pilot_results.json
```

## Pilot results

Data split 80/10/10 with random seed 42. chrF is shown with a bootstrap 95% confidence interval.

| Language | Test pairs | Copy-source chrF / BLEU | TF-IDF retrieval chrF / BLEU |
|----------|-----------:|-------------------------|------------------------------|
| Twi      | 1,011      | 14.1 [13.5, 14.9] / 1.8 | 24.6 [23.7, 25.5] / 6.6      |
| Ewe      | 346        | 15.4 [14.7, 16.3] / 1.6 | 22.4 [21.5, 23.5] / 3.9      |
| Ga       | 814        | 13.3 [12.6, 14.3] / 1.9 | 22.8 [21.9, 23.6] / 4.6      |

These scores come from general-domain GhanaNLP sentences, not the educational test set.

## Reproducibility

All random operations use fixed seeds: 42 for the data split, and 13, 42 and 2026 for model training. Running the two scripts above reproduces the table exactly.