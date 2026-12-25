# Which phone is vibrating?

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

A small neural network listens to a vibration and says if the phone is an iPhone or a Samsung. The project shows how a model that looks perfect fails when the conditions change, and how much some new labels help (active learning).

```mermaid
flowchart LR
    A[13 recordings<br>10 s each] --> B[Windows of 20 ms]
    B --> C[13 MFCC<br>for each window]
    C --> D[Small network<br>PyTorch]
    D --> E[iPhone or Samsung]
```

## Results

Mean of 15 runs, with a 95 % confidence interval. All numbers are in [results.md](results.md).

**1. The first score was too good.** The first version put windows of the same recording in the training and in the test. A test with new recordings from the other microphone is harder:

| Test, phone without a case, on a PC | Accuracy |
|---|---|
| Windows of the same recordings | 99.8 % ± 0.1 |
| New recordings, PC microphone | 97.6 % ± 1.9 |
| New recordings, Mac microphone | 71.7 % ± 8.6 |

**2. A new surface breaks the model.** On a table, it gets 61.0 % ± 1.7. A random answer gets 50 %.

**3. New labels help, but the way to choose them does not matter here.** The new windows come from phones with a case:

| New labels | Random | Diversity | Uncertainty, then diversity |
|---|---|---|---|
| 20 % | 77.7 % ± 2.0 | 77.1 % ± 2.7 | 79.2 % ± 2.3 |
| 30 % | 77.6 % ± 2.1 | 76.5 % ± 2.5 | 77.6 % ± 1.7 |
| 40 % | 77.7 % ± 1.6 | 77.5 % ± 2.2 | 77.5 % ± 2.2 |

The same extra training without new labels gives 60.4 % ± 2.0, so the gain comes from the labels.

**4. The model does not recognise every recording.** With 12 recordings in the training and one in the test, the accuracy goes from 6.6 % to 100 %. In two of the 13 cases the model is almost always wrong. So this project does not prove that it can recognise any iPhone or any Samsung.

## Run it

```bash
pip install -r requirements.txt
python -m vibration              # all results, about 10 minutes on 4 cores
python -m vibration --runs 2     # a quick look, less than 2 minutes
```

## Test it

```bash
pip install -r requirements-dev.txt
pytest
```

One test gives random numbers to the experiment and checks that the score is close to 50 %. If random numbers got a good score, the experiment would be cheating.

## How it works

- `recordings.py` lists the 13 recordings with their conditions: microphone, case, surface.
- `audio.py` decodes the sound with ffmpeg and computes the MFCC, which describe the shape of the sound. The first version also used 13 standard deviations, but they were always zero, because each window gave only one value.
- `model.py` is a network with two hidden layers. The scale of the features comes from the training data only.
- `strategies.py` has the three ways to choose windows. They never see the labels.
- `experiment.py` answers the questions above.

## Limits

- There are very few recordings: 13, of about 10 seconds. The confidence intervals show the change between runs, not between phones.
- There is no recording of an iPhone with a case on a table, so the new labels are not balanced.
- The model decides on 20 ms alone. A vote over one second was not tested.

## Credits

Reworked in December 2026 with the help of Claude. The commits show it.
