"""
Eye Tracking Utilities for RL Integration
Provides functions to extract eye features in RL-compatible format
"""

import numpy as np


def detect_events_ivt(positions_with_timestamps, velocity_threshold=0.005, min_event_duration=20):
    """
    Detect fixations and saccades using IVT (I-VT) algorithm.
    
    Args:
        positions_with_timestamps: List of (timestamp_ms, x, y) tuples
        velocity_threshold: Velocity threshold in px/ms
        min_event_duration: Minimum event duration in ms
    
    Returns:
        fixations: List of fixation events
        saccades: List of saccade events
    """
    if len(positions_with_timestamps) < 2:
        return [], []
    
    fixations = []
    saccades = []
    
    data = np.array(positions_with_timestamps)
    timestamps_ms = data[:, 0]
    x_coords = data[:, 1]
    y_coords = data[:, 2]
    
    dt_ms = np.diff(timestamps_ms)
    dx = np.diff(x_coords)
    dy = np.diff(y_coords)
    velocities = np.sqrt(dx**2 + dy**2) / np.where(dt_ms > 0, dt_ms, 1e-9)
    
    event_types = (velocities > velocity_threshold).astype(int)
    
    current_event_type = None
    current_event_start_time = 0.0
    current_event_start_idx = 0
    
    for i in range(len(event_types)):
        current_point_time = timestamps_ms[i+1]
        
        if current_event_type is None:
            current_event_type = event_types[i]
            current_event_start_time = timestamps_ms[i]
            current_event_start_idx = i
            continue
        
        if event_types[i] != current_event_type:
            event_duration = current_point_time - current_event_start_time
            if event_duration >= min_event_duration:
                event_data = {
                    'start_time': current_event_start_time,
                    'end_time': current_point_time,
                    'duration': event_duration
                }
                if current_event_type == 0:
                    fixations.append(event_data)
                else:
                    saccades.append(event_data)
            
            current_event_type = event_types[i]
            current_event_start_time = current_point_time
            current_event_start_idx = i + 1
    
    if current_event_type is not None:
        last_point_time = timestamps_ms[-1]
        event_duration = last_point_time - current_event_start_time
        if event_duration >= min_event_duration:
            event_data = {
                'start_time': current_event_start_time,
                'end_time': last_point_time,
                'duration': event_duration
            }
            if current_event_type == 0:
                fixations.append(event_data)
            else:
                saccades.append(event_data)
    
    return fixations, saccades


def calculate_eye_features_for_dyslexia_predictor(eye_positions, word_count=100):
    """
    Calculate eye features exactly as used in dyslexia_predictor.py for model prediction.
    
    Returns features in the format:
    - n_sacc_trial_mean: Mean saccades per word
    - duration_ms_std: Average std dev of fixation duration (seconds)
    - n_sacc_trial_sum: Total saccades
    - duration_ms_max: Max fixation duration (seconds)
    - duration_ms_mean: Mean fixation duration (seconds)
    - n_fix_mean: Mean fixations per word
    """
    if not eye_positions or len(eye_positions) < 2:
        return {
            "n_sacc_trial_mean": 0.0,
            "duration_ms_std": 0.0,
            "n_sacc_trial_sum": 0.0,
            "duration_ms_max": 0.0,
            "duration_ms_mean": 0.0,
            "n_fix_mean": 0.0
        }
    
    # Detect fixations and saccades
    velocity_threshold = 0.005  # px/ms
    min_duration_ms = 20
    
    fixations, saccades = detect_events_ivt(eye_positions, velocity_threshold, min_duration_ms)
    
    # Calculate fixation statistics
    if fixations:
        fixation_durations_ms = [f['duration'] for f in fixations]
        mean_fix_dur_ms = np.mean(fixation_durations_ms)
        std_fix_dur_ms = np.std(fixation_durations_ms)
        max_fix_dur_ms = np.max(fixation_durations_ms)
    else:
        mean_fix_dur_ms = 0.0
        std_fix_dur_ms = 0.0
        max_fix_dur_ms = 0.0
    
    # Calculate features as in dyslexia_predictor.py
    # n_sacc_trial_mean = saccades per word
    n_sacc_trial_mean = len(saccades) / max(1, word_count)
    
    # duration_ms_std = std dev of fixation duration (in seconds)
    duration_ms_std = std_fix_dur_ms / 1000.0
    
    # n_sacc_trial_sum = total saccades
    n_sacc_trial_sum = len(saccades)
    
    # duration_ms_max = max fixation duration (in seconds)
    duration_ms_max = max_fix_dur_ms / 1000.0
    
    # duration_ms_mean = mean fixation duration (in seconds)
    duration_ms_mean = mean_fix_dur_ms / 1000.0
    
    # n_fix_mean = fixations per word
    n_fix_mean = len(fixations) / max(1, word_count)
    
    return {
        "n_sacc_trial_mean": n_sacc_trial_mean,
        "duration_ms_std": duration_ms_std,
        "n_sacc_trial_sum": n_sacc_trial_sum,
        "duration_ms_max": duration_ms_max,
        "duration_ms_mean": duration_ms_mean,
        "n_fix_mean": n_fix_mean
    }


def calculate_eye_features_for_rl(eye_positions, estimated_words=50):
    """
    Calculate eye features in the format expected by RL system.
    
    Args:
        eye_positions: List of (timestamp_ms, x, y) tuples
        estimated_words: Estimated number of words processed (for per-word metrics)
    
    Returns:
        Dictionary with RL-compatible eye features:
        - duration_ms_mean: Mean fixation duration in seconds
        - duration_ms_std: Std dev of fixation duration in seconds
        - n_fix_mean: Mean fixations per word
        - n_sacc_trial_mean: Mean saccades per word
        - regression_rate: Rate of backward saccades (0-1)
        - gaze_stability: Gaze stability metric (0-1)
    """
    if not eye_positions or len(eye_positions) < 2:
        return {
            "duration_ms_mean": 0.0,
            "duration_ms_std": 0.0,
            "n_fix_mean": 0.0,
            "n_sacc_trial_mean": 0.0,
            "regression_rate": 0.0,
            "gaze_stability": 0.5
        }
    
    # Convert to numpy array
    data = np.array(eye_positions)
    timestamps_ms = data[:, 0]
    x_coords = data[:, 1]
    y_coords = data[:, 2]
    
    # Detect fixations and saccades
    velocity_threshold = 0.005  # px/ms
    min_duration_ms = 20
    
    fixations, saccades = detect_events_ivt(eye_positions, velocity_threshold, min_duration_ms)
    
    # Calculate fixation statistics (convert to seconds)
    if fixations:
        fixation_durations_ms = [f['duration'] for f in fixations]
        mean_fix_dur_ms = np.mean(fixation_durations_ms)
        std_fix_dur_ms = np.std(fixation_durations_ms)
    else:
        mean_fix_dur_ms = 0.0
        std_fix_dur_ms = 0.0
    
    # Calculate per-word metrics
    estimated_words = max(1, estimated_words)
    fixations_per_word = len(fixations) / estimated_words
    saccades_per_word = len(saccades) / estimated_words
    
    # Calculate regression rate (backward saccades / total saccades)
    regression_count = 0
    for i in range(len(saccades) - 1):
        if i < len(x_coords) - 1:
            # Check if movement is backward (leftward for reading)
            if x_coords[i+1] < x_coords[i]:
                regression_count += 1
    
    regression_rate = regression_count / len(saccades) if saccades else 0.0
    
    # Calculate gaze stability (inverse of std of fixation positions)
    if fixations:
        fixation_positions = []
        for fix in fixations:
            # Estimate fixation position from timestamps
            start_time = fix['start_time']
            end_time = fix['end_time']
            
            # Find corresponding indices
            start_idx = np.argmin(np.abs(timestamps_ms - start_time))
            end_idx = np.argmin(np.abs(timestamps_ms - end_time))
            
            if start_idx < len(x_coords) and end_idx < len(x_coords):
                avg_x = np.mean(x_coords[start_idx:end_idx+1])
                avg_y = np.mean(y_coords[start_idx:end_idx+1])
                fixation_positions.append((avg_x, avg_y))
        
        if fixation_positions:
            positions_array = np.array(fixation_positions)
            x_std = np.std(positions_array[:, 0])
            y_std = np.std(positions_array[:, 1])
            # Gaze stability: higher is better (inverse of std)
            gaze_stability = 1.0 / (1.0 + x_std + y_std)
        else:
            gaze_stability = 0.5
    else:
        gaze_stability = 0.5
    
    return {
        "duration_ms_mean": mean_fix_dur_ms / 1000.0,  # Convert to seconds
        "duration_ms_std": std_fix_dur_ms / 1000.0,    # Convert to seconds
        "n_fix_mean": fixations_per_word,
        "n_sacc_trial_mean": saccades_per_word,
        "regression_rate": regression_rate,
        "gaze_stability": gaze_stability
    }

