# Integrated Dyslexia Intervention System

## Overview

This system integrates dyslexia detection, reinforcement learning-based adaptive training, and real-time eye tracking to create a complete intervention platform.

## System Architecture

### Complete Flow
1. **Detection** → Eye tracking assessment → Dyslexia prediction
2. **Learning Plan** → RL system generates personalized exercise recommendations
3. **RL-based Training** → Adaptive exercise selection based on performance
4. **Eye Tracking** → Real-time feature extraction during exercises
5. **RL Update** → Automatic reward logging and policy updates

## Components

### 1. Main Application (`integrated_dyslexia_system.py`)
- **IntegratedDyslexiaSystem**: Main application class that orchestrates all components
- Handles user registration, detection, learning plan, and exercise execution
- Manages eye tracking during exercises
- Connects to RL system for recommendations and outcome recording

### 2. Exercise Games (`exercise_games.py`)
Interactive Tkinter games for different exercise types:

- **PhonemeSegmentationGame**: Break words into phonemes
- **LetterHuntGame**: Find target letters in a grid
- **OculomotorGame**: Track moving visual targets
- **FluencyExercise**: Timed reading practice
- **ComprehensionExercise**: Reading comprehension questions
- **GenericExercise**: Fallback for exercises without specific games

### 3. Eye Tracking Utilities (`eye_tracking_utils.py`)
- **calculate_eye_features_for_rl()**: Extracts eye features in RL-compatible format
- **detect_events_ivt()**: IVT algorithm for fixation/saccade detection
- Features extracted:
  - Fixation duration (mean, std)
  - Fixations per word
  - Saccades per word
  - Regression rate
  - Gaze stability

### 4. RL System (`RL.py`)
- LinUCB contextual bandit for exercise recommendation
- Reward computation based on performance improvements
- Mastery tracking per domain
- Database storage for all interactions

### 5. Dyslexia Predictor (`dyslexia_predictor.py`)
- XGBoost model training and prediction
- Feature extraction from eye tracking data

## Features

### Real-time Eye Tracking Integration
- Eye tracking runs during all exercises
- Features extracted in real-time:
  - Fixation mean and standard deviation
  - Regressions (backward saccades)
  - Saccades per word
  - Gaze stability metrics

### Automatic Reward Logging
- After each exercise completion:
  - Behavior metrics (accuracy, speed, latency)
  - Eye tracking features
  - Exercise measurements (time, hints, score)
  - Reward computed and logged
  - RL policy updated

### Treatment Goals
- **Eye Movement Training**: Oculomotor exercises
- **Fluency Training**: Reading speed and accuracy
- **Phonological Training**: Phoneme awareness and manipulation

### Exercise Mapping
All exercise IDs from RL system are mapped to interactive games:
- `PHONO_*_SEGMENT*` → Phoneme Segmentation Game
- `PHONO_*_LETTER_HUNT` → Letter Hunt Game
- `OCU_*` → Oculomotor Game
- `FLU_*` → Fluency Exercise
- `COMP_*` → Comprehension Exercise
- Others → Generic Exercise

## Usage

### Running the System

```bash
python main.py
```

Or directly:
```bash
python integrated_dyslexia_system.py
```

### Requirements

1. **Webcam**: Required for eye tracking
2. **Model File**: `dyslexia_xgboost_model.json` (trained model)
3. **Dependencies**:
   - tkinter
   - opencv-python (cv2)
   - numpy
   - pandas
   - xgboost
   - sqlite3 (built-in)

### System Flow

1. **Welcome Screen**: Enter student information
2. **Detection Phase**: 
   - Read sample text while eye tracking runs
   - Dyslexia prediction made
   - Treatment goals determined
3. **Learning Plan**: 
   - RL system recommends first exercise
   - Based on initial assessment
4. **Exercise Execution**:
   - Interactive game launches
   - Eye tracking active during exercise
   - Real-time feedback provided
5. **Completion**:
   - Results recorded automatically
   - Reward computed
   - RL policy updated
   - Next exercise recommended

## Database

The system uses SQLite database (`adaptive_tutor.db`) to store:
- Learner information
- Exercise catalog
- All interactions (with behavior, eye, and measurement data)
- LinUCB parameters per exercise
- Mastery levels per domain
- Mastery history

## Eye Tracking Features for RL

The RL system expects eye features in this format:
```python
{
    "duration_ms_mean": float,      # Mean fixation duration (seconds)
    "duration_ms_std": float,        # Std dev of fixation duration (seconds)
    "n_fix_mean": float,             # Mean fixations per word
    "n_sacc_trial_mean": float,      # Mean saccades per word
    "regression_rate": float,        # Rate of backward saccades (0-1)
    "gaze_stability": float          # Gaze stability metric (0-1)
}
```

## Exercise Types

### Phonological Exercises
- Phoneme segmentation
- Letter identification
- Sound manipulation
- Blending practice

### Fluency Exercises
- Timed word lists
- Phrase reading
- Passage fluency
- Prosody training

### Comprehension Exercises
- Main idea identification
- Inference questions
- Vocabulary in context
- Sequence building

### Oculomotor Exercises
- Smooth pursuit
- Saccade training
- Anti-saccade control
- Regression reduction

## Notes

- Eye tracking requires good lighting and face visibility
- The system adapts difficulty based on performance
- All exercises support real-time eye tracking
- Rewards are automatically computed and logged
- The RL system learns from each interaction to improve recommendations

## Troubleshooting

1. **Webcam not detected**: Check camera permissions and connections
2. **Eyes not detected**: Ensure good lighting and face the camera directly
3. **Model not found**: Train the model using `dyslexia_predictor.py` first
4. **Database errors**: The database is created automatically on first run

## Future Enhancements

- Additional exercise types
- More sophisticated eye tracking algorithms
- Real-time performance visualization
- Progress dashboards
- Multi-session tracking

