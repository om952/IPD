"""
Main Entry Point for Integrated Dyslexia Intervention System

This is the main file to run the complete dyslexia intervention system.
It integrates:
- Dyslexia Detection (using eye tracking and XGBoost model)
- Learning Plan Generation
- RL-based Adaptive Training
- Real-time Eye Tracking during exercises
- Automatic Reward Logging
- Progress Tracking

Usage:
    python main.py

Requirements:
    - Webcam for eye tracking
    - Trained XGBoost model (dyslexia_xgboost_model.json)
    - All dependencies installed (see requirements.txt)
"""

import tkinter as tk
from integrated_dyslexia_system import IntegratedDyslexiaSystem

if __name__ == "__main__":
    print("=" * 60)
    print("Dyslexia Intervention System")
    print("=" * 60)
    print("\nStarting application...")
    print("Make sure you have:")
    print("  - Webcam connected and working")
    print("  - Good lighting for eye tracking")
    print("  - Trained model file (dyslexia_xgboost_model.json)")
    print("\n" + "=" * 60 + "\n")
    
    root = tk.Tk()
    app = IntegratedDyslexiaSystem(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

