# Phone recognition from vibration sound, with active learning

Can a small neural network tell an iPhone from a Samsung phone by the sound of its vibration? And how many new recordings does it need when the conditions change?

## The experiment

- **Data**: 13 recordings, from two microphones. The phones are with or without a case, on a table or on a PC.
- **Features**: MFCC mean and standard deviation, on windows of 20 ms.
- **Model**: a network with two hidden layers (PyTorch).
- **Domain A** (training): phones without a case, on a PC.
- **Domain B** (new conditions): phones without a case, on a table.
- **Active learning**: the script labels 20, 30 or 40 % of the recordings made with a case, and trains again. It compares three ways to choose them.

## Results

Mean accuracy over 15 runs, with a 95 % confidence interval:

| Case | Accuracy |
|---|---|
| Domain A, no new data | 99.8 % ± 0.1 |
| Domain B, no new data | 58.6 % ± 1.0 |

| New labels | Random | Diversity (k-means) | Uncertainty, then diversity |
|---|---|---|---|
| 20 % | 70.3 % ± 1.7 | 68.0 % ± 1.6 | 70.5 % ± 1.9 |
| 30 % | 70.2 % ± 1.8 | 69.0 % ± 1.8 | 70.4 % ± 2.3 |
| 40 % | 70.3 % ± 1.5 | 69.1 % ± 1.9 | 68.8 % ± 2.0 |

**What this shows:** a model that looks perfect fails when the surface changes. Some new labels add about 12 points. The clever choices are not better than a random choice here, because the intervals overlap.

**Limit:** in domain A, the training and test windows come from the same recordings, so 99.8 % is too optimistic.

## Run it

```bash
pip install -r requirements.txt
python al.py
```

The full output of the last run is in [results.txt](results.txt).
