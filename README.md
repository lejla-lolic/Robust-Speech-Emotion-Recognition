# Robust-Speech-Emotion-Recognition

Speech emotion recognition (SER) is a field of study concerned with detecting someone's emotions from the sound of their voice, not their words. It has applications in different areas, such as call centers, voice assistants or mental health research.

Testing SER models in a controlled environment often has much better results than those obtained in the real world, due to background noise, different speakers and blended emotions. Throughout this project, we aim to answer the question: how much does the performance of an SER model drop when a speech emotion classifier is tested on speakers it has not heard, and on noisy audio?  

## Datasets used

The main dataset for training our model is CREMA-D. It has 91 actors of different ages and several ethnic groups, reading 12 different sentences. It can be found on the following link: https://www.kaggle.com/datasets/ejlok1/cremad. (licensed under ODbL 1.0 / DbCL 1.0)

For cross-corpus test, we also use RAVDESS dataset. It contains 1440 files, created by 24 professional actors (12 male and 12 female). It can be downloaded from the following link: https://zenodo.org/records/1188976. (licensed under CC BY-NC-SA 4.0)

CREMA-D has six emotion classes and RAVDESS has eight, so both are restricted to the six they share: angry, disgust, fearful, happy, neutral and sad (RAVDESS "calm" and "surprised" are left out). We use CREMA-D as the main dataset because it has more data (7,442 vs. 1,440 clips), more speakers (91 vs. 24), more varied demographics and more sentences (12 vs. 2), whereas RAVDESS actors speak with a neutral North American accent.

## Approach
### Split:
Speakers were split into train (63), validation (9) and test (19) sets, stratified by gender, with seed 42. No speaker appears in more than one set, so a model cannot score well just by recognising voices it has already heard.

### Features:
Per clip, there are 127 acoustic features: MFCCs and their deltas, pitch, energy, zero-crossing rate and spectral features, as well as log-mel spectrograms for the CNN.

### Models:
We have trained two baseline models: majority-class and MFCC + SVM. Furthermore, we have trained classic classifiers: SVM, Random Forest and XGBoost on all features, tuned with speaker-grouped cross-validation on the training speakers, as well as a small CNN on mel spectrograms as an extension.

### Metrics:
Our main metrics are macro-F1, per-class F1 and confusion matrices.

## Results
| Model | Features | CV macro-F1 | Validation macro-F1 | Test macro-F1 |
| --- | --- | --- | --- | --- |
| Majority class | none | - | - | - |
| MFCC + SVM | 40 MFCC | - | - | - |
| SVM (tuned) | 127 | - | - | - |
| Random Forest (tuned) | 127 | - | - | - |
| XGBoost (tuned) | 127 | - | - | - |
| SVM | 128 mel summaries | - | - | - |
| CNN | log-mel spectrograms | - | - | - |

## Key findings

## Repository structure

## Setup

## Reproducibility 

## Demo

## Limitations and ethics

## Authors
