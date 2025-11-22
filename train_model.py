"""
Train Dyslexia Prediction Model from All_data.zip

This script:
1. Extracts All_data.zip if needed
2. Processes the dataset from All_data/
3. Trains XGBoost model on the data
4. Saves model to dyslexia_xgboost_model.json

Run this before using the integrated system to ensure the model is trained.
"""

import os
import sys

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dyslexia_predictor import main

if __name__ == "__main__":
    print("="*60)
    print("Training Dyslexia Prediction Model from All_data.zip")
    print("="*60)
    print()
    
    main()
    
    print("\n" + "="*60)
    print("Training complete!")
    print("You can now run the integrated system: python main.py")
    print("="*60)

