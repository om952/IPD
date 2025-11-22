# Training the Dyslexia Prediction Model

## Overview

The dyslexia prediction model is trained using the `All_data.zip` dataset. This model is then used in the integrated system to classify whether a person is dyslexic or not based on eye tracking features.

## Training the Model

### Step 1: Train the Model

Run the training script to extract `All_data.zip` and train the model:

```bash
python dyslexia_predictor.py
```

Or use the convenience script:

```bash
python train_model.py
```

### What Happens During Training

1. **Extraction**: If `All_data` directory doesn't exist, `All_data.zip` is automatically extracted
2. **Data Processing**: 
   - Loads labels from `All_data/dyslexia_class_label.csv`
   - Processes metrics files from `All_data/data/`
   - Extracts features: n_sacc_trial_mean, duration_ms_std, n_sacc_trial_sum, duration_ms_max, duration_ms_mean, n_fix_mean
3. **Model Training**:
   - Uses 5-fold cross-validation
   - Trains XGBoost classifier with:
     - n_estimators=1000
     - learning_rate=0.05
     - max_depth=6
     - random_state=42
4. **Model Saving**: Saves trained model to `dyslexia_xgboost_model.json`

### Step 2: Use the Model

Once trained, the integrated system (`main.py`) will automatically load and use this model for predictions.

## Model Features

The model uses 6 features extracted from eye tracking data:

1. **n_sacc_trial_mean**: Mean saccades per word
2. **duration_ms_std**: Standard deviation of fixation duration (seconds)
3. **n_sacc_trial_sum**: Total saccades across all texts
4. **duration_ms_max**: Maximum fixation duration (seconds)
5. **duration_ms_mean**: Mean fixation duration (seconds)
6. **n_fix_mean**: Mean fixations per word

## Classification

- **Threshold**: 0.25 (as in dyslexia_predictor.py)
- **Output**: 
  - Dyslexic (if probability >= 0.25)
  - Non-Dyslexic (if probability < 0.25)

## Dataset Structure

The `All_data.zip` should contain:
```
All_data/
├── data/
│   ├── subject_1_Syllables_metrics.csv
│   ├── subject_1_Meaningful_metrics.csv
│   ├── subject_1_Pseudo_metrics.csv
│   ├── subject_2_...
│   └── ...
└── dyslexia_class_label.csv
```

## Notes

- The model is trained once and then reused for all predictions
- If the model file doesn't exist, the integrated system will prompt you to train it
- The model uses the same feature extraction method as in `eye_tracking.py`
- All predictions use the trained model from `All_data.zip`

