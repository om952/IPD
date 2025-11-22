# Quick Start Guide

## Running the System

1. **Start the application:**
   ```bash
   python main.py
   ```

2. **Enter student information:**
   - Full Name
   - Student ID
   - Age (optional)
   - Grade (optional)

3. **Detection Phase:**
   - Position yourself in front of the webcam
   - Ensure good lighting
   - Click "Start Reading & Detection"
   - Read the displayed text naturally
   - Wait for detection to complete (30 seconds)

4. **Learning Plan:**
   - Review detection results
   - See recommended exercise
   - Click "Start Exercise"

5. **Exercise Execution:**
   - Interactive game will launch
   - Eye tracking is active automatically
   - Complete the exercise
   - Results are automatically logged

6. **Continue Training:**
   - System recommends next exercise
   - Continue or return to start

## Exercise Types

### Phoneme Segmentation
- Break words into individual sounds
- Type phonemes separated by spaces
- Example: "cat" → "c a t"

### Letter Hunt
- Find target letters in a grid
- Click on cells containing the target letter
- Find all instances to complete

### Oculomotor Training
- Follow moving red target with your eyes
- Keep your eyes on the target
- Exercise runs for 30 seconds

### Fluency Training
- Read passages aloud
- Timer tracks reading speed
- WPM (words per minute) calculated

### Comprehension
- Read passages
- Answer comprehension questions
- Type answers in the input field

## Troubleshooting

### Webcam Issues
- Ensure webcam is connected
- Check camera permissions
- Try restarting the application

### Eye Detection Issues
- Improve lighting
- Face camera directly
- Remove glasses if possible
- Ensure face is fully visible

### Model Not Found
- Train model first: `python dyslexia_predictor.py`
- Ensure `dyslexia_xgboost_model.json` exists

### Exercise Not Launching
- Check console for error messages
- Ensure all dependencies are installed
- Verify exercise ID mapping

## System Requirements

- Python 3.7+
- Webcam
- Good lighting
- Trained XGBoost model
- Dependencies:
  - tkinter
  - opencv-python
  - numpy
  - pandas
  - xgboost

## Tips for Best Results

1. **Eye Tracking:**
   - Sit at consistent distance from camera
   - Maintain good posture
   - Avoid sudden head movements

2. **Exercises:**
   - Take your time
   - Focus on accuracy
   - Use hints if needed

3. **Progress:**
   - Complete multiple exercises
   - System learns from each session
   - Difficulty adapts automatically

## Support

For issues or questions:
- Check README_INTEGRATION.md for detailed documentation
- Review INTEGRATION_SUMMARY.md for system overview
- Check console output for error messages

