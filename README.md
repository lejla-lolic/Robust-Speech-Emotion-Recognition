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
| Majority class | none | - | 0.049 | - |
| MFCC + SVM | 40 MFCC | - | 0.517 | - |
| SVM (tuned) | 127 acoustic | 0.521 | 0.544 | 0.580 |
| Random Forest (tuned) | 127 acoustic | 0.490 | 0.471 | - |
| XGBoost (tuned) | 127 acoustic | 0.519 | 0.533 | - |
| SVM | 128 mel summaries | 0.466 | 0.481 | - |
| CNN | log-mel spectrograms | - | 0.437 | 0.461 |
| CNN (tuned) | log-mel spectrograms | 0.549 | 0.525 | 0.520 |

Dashes mean that the score was not computed. Test scores are reported only for the selected model and for the CNN extension. 

## Key findings
- The tuned SVM was selected, with 0.580 macro-F1 and 0.608 PR-AUC on unseen test speakers.
- A random split scored 0.590 against 0.556 for a speaker-independent split (5-fold CV), so random splitting overstates performance on new speakers.
- White noise at 20 dB SNR reduced macro-F1 on unseen speakers from 0.582 to 0.337.
- Cross-corpus transfer to RAVDESS failed (0.051): the model predicted "happy" for every clip.

## Repository structure
| file | content |
| --- | --- |
| 01_data_and_split | metadata loading, label mapping, ethics notes, and speaker-independent split generation |
| 02_feature_analysis | MFCC, pitch, energy, and spectral feature inspection |
| 03_models | majority-class baseline, SVM, Random Forest and XGBoost on saved features |
| 04_tuning_and_evaluation | hyperparameter tuning, mel comparisons, test-set evaluation, demo model export |
| 05_robustness_and_cross_corpus | noise robustness checks and cross-corpus evaluation on RAVDESS |
| 06_cnn | GPU-based CNN training on log-mel spectrograms |
| ser/ | shared Python modules |

## Setup
The notebooks are written for Google Colab. Save the `MLST project` and `MLST_features` folders to "My Drive". Dependencies are listed in `requirements.txt`.

## Reproducibility 
Run notebooks 01 to 06 in order. Audio is downloaded automatically when needed. The split is saved in `split_protocol.json` (seed 42). Notebook 06 needs a GPU runtime. Small run-to-run differences are possible.

## Demo
The app estimates six emotions from a person's voice: angry, disgust, fearful, happy, neutral and sad.

Click **Record** to record your voice (up to 30 seconds), or **Upload** to choose an audio file from your device (up to 20 MB). "Soundwaves" move inside the circle while the sound is recorded and processed, and then the emotions appear with their percentages.

The GUI is written in HTML, CSS and JavaScript (`ui/index.html`) and connected to the Python code through a Streamlit component in `app.py`. The GUI sends the audio to Python, where `features.py` uses the librosa library to compute 127 audio features (MFCCs, pitch, energy and spectral features). `predict.py` passes them to an SVM model (`svm_demo.joblib`), trained in Google Colab, and returns the percentages to the GUI.
The code is hosted on GitHub and the app is deployed on Streamlit Community Cloud, so it opens in a browser with no installation.

App: https://emotionapp.streamlit.app/

## Limitations and ethics
Both datasets contain acted English speech, so results may not carry over to real conversations. Performance was not evaluated by gender, age or ethnicity. The model is very sensitive to noise and is a research prototype, not suitable for decisions about people.

## Authors
- Čivić Amina
- Lolić Lejla
- Popović Matea 
