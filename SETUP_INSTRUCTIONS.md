# Setup Instructions for Dyslexia Prediction System

## Overview

This system uses the `All_data.zip` dataset to train a dyslexia prediction model, which is then used to classify whether a person is dyslexic or not based on eye tracking features.

## Step-by-Step Setup

### Step 1: Train the Model from All_data.zip

Before using the integrated system, you must train the model using the `All_data.zip` dataset:

```bash
python dyslexia_predictor.py
```

**What this does:**
1. Automatically extracts `All_data.zip` if needed
2. Processes all metrics files from `All_data/data/`
3. Extracts features from eye tracking data
4. Trains XGBoost model using 5-fold cross-validation
5. Saves model to `dyslexia_xgboost_model.json`

**Expected output:**
- Model training progress
- Cross-validation results
- Model saved confirmation

### Step 2: Run the Integrated System

Once the model is trained, run the integrated system:

```bash
python main.py
```

The system will:
- Load the trained model from `dyslexia_xgboost_model.json`
- Use it to classify users as dyslexic or non-dyslexic
- Provide personalized learning plans based on classification

## Model Training Details

### Dataset
- **Source**: `All_data.zip`
- **Structure**:
  - `All_data/data/` - Contains metrics CSV files for each subject
  - `All_data/dyslexia_class_label.csv` - Contains class labels (dyslexic/non-dyslexic)

### Features Extracted
The model uses 6 features calculated from eye tracking data:
1. `n_sacc_trial_mean` - Mean saccades per word
2. `duration_ms_std` - Standard deviation of fixation duration
3. `n_sacc_trial_sum` - Total saccades
4. `duration_ms_max` - Maximum fixation duration
5. `duration_ms_mean` - Mean fixation duration
6. `n_fix_mean` - Mean fixations per word

### Model Configuration
- **Algorithm**: XGBoost Classifier
- **Objective**: binary:logistic
- **Parameters**:
  - n_estimators: 1000
  - learning_rate: 0.05
  - max_depth: 6
  - random_state: 42
- **Evaluation**: 5-fold stratified cross-validation
- **Threshold**: 0.25 (for classification)

## Classification Process

1. **Data Collection**: Eye tracking data collected during reading of 3 texts
2. **Feature Extraction**: Features calculated exactly as in training
3. **Prediction**: Model predicts probability of dyslexia
4. **Classification**: 
   - If probability >= 0.25 → Dyslexic
   - If probability < 0.25 → Non-Dyslexic

## Troubleshooting

### Model Not Found
If you see "Model Not Available":
1. Run `python dyslexia_predictor.py` to train the model
2. Ensure `All_data.zip` is in the project directory
3. Check that `dyslexia_xgboost_model.json` is created after training

### All_data.zip Not Found
- Ensure `All_data.zip` is in the project root directory
- The script will automatically extract it if needed

### Training Errors
- Check that `All_data.zip` contains:
  - `All_data/data/` directory with metrics files
  - `All_data/dyslexia_class_label.csv` file
- Ensure all required packages are installed: `pip install -r requirements.txt`

## Files

- `dyslexia_predictor.py` - Model training script (uses All_data.zip)
- `train_model.py` - Convenience wrapper for training
- `integrated_dyslexia_system.py` - Main system (uses trained model)
- `dyslexia_xgboost_model.json` - Trained model (created after training)
- `All_data.zip` - Training dataset

## Notes

- The model is trained once and reused for all predictions
- The same feature extraction method is used in both training and prediction
- All predictions use the model trained from `All_data.zip`

