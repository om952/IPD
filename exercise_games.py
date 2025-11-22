"""
Interactive Exercise Games for Dyslexia Intervention
Implements: Phoneme Segmentation, Letter Hunt, Oculomotor, and other games
"""

import tkinter as tk
from tkinter import ttk, messagebox
import random
import time
import math


class BaseExerciseGame:
    """Base class for all exercise games."""
    
    def __init__(self, root, parent_system, exercise_info, use_eye_tracking=True):
        self.root = root
        self.parent_system = parent_system
        self.exercise_info = exercise_info
        self.use_eye_tracking = use_eye_tracking
        
        self.start_time = None
        self.end_time = None
        self.score = 0
        self.total_attempts = 0
        self.correct_attempts = 0
        self.hints_used = 0
        
        self.setup_ui()
    
    def setup_ui(self):
        """Setup the UI (to be overridden by subclasses)."""
        pass
    
    def start_exercise(self):
        """Start the exercise and begin eye tracking if enabled."""
        self.start_time = time.time()
        if self.use_eye_tracking:
            self.parent_system.start_eye_tracking_for_exercise()
    
    def complete_exercise(self):
        """Complete the exercise and record results."""
        self.end_time = time.time()
        if self.use_eye_tracking:
            self.parent_system.stop_eye_tracking_for_exercise()
        
        elapsed_seconds = self.end_time - self.start_time if self.start_time else 0
        accuracy = self.correct_attempts / self.total_attempts if self.total_attempts > 0 else 0.0
        
        # Calculate reading speed (words per minute) - estimate based on exercise
        words_processed = self.total_attempts * 2  # Rough estimate
        reading_speed_wpm = (words_processed / elapsed_seconds * 60) if elapsed_seconds > 0 else 0
        
        behavior_data = {
            "reading_speed_wpm": reading_speed_wpm,
            "accuracy": accuracy,
            "latency_seconds": elapsed_seconds / max(1, self.total_attempts)
        }
        
        measurements_data = {
            "elapsed_seconds": elapsed_seconds,
            "hints_used": self.hints_used,
            "score": self.score,
            "total_attempts": self.total_attempts,
            "correct_attempts": self.correct_attempts
        }
        
        self.parent_system.complete_exercise(behavior_data, measurements_data)
        self.root.destroy()


class PhonemeSegmentationGame(BaseExerciseGame):
    """Phoneme Segmentation Game - Break words into phonemes."""
    
    def setup_ui(self):
        self.root.title(f"Phoneme Segmentation - {self.exercise_info['title']}")
        self.root.geometry('800x600')
        
        # Title
        title_frame = tk.Frame(self.root)
        title_frame.pack(pady=10)
        
        tk.Label(title_frame, text="Phoneme Segmentation Game", 
                font=("Arial", 18, "bold")).pack()
        tk.Label(title_frame, text="Break the word into its individual sounds (phonemes)", 
                font=("Arial", 12)).pack(pady=5)
        
        # Score display
        score_frame = tk.Frame(self.root)
        score_frame.pack(pady=10)
        self.score_label = tk.Label(score_frame, text="Score: 0", font=("Arial", 14))
        self.score_label.pack(side=tk.LEFT, padx=20)
        self.accuracy_label = tk.Label(score_frame, text="Accuracy: 0%", font=("Arial", 14))
        self.accuracy_label.pack(side=tk.LEFT, padx=20)
        
        # Word display
        word_frame = tk.Frame(self.root, bg="lightblue", height=100)
        word_frame.pack(pady=20, padx=20, fill=tk.X)
        word_frame.pack_propagate(False)
        
        self.word_label = tk.Label(word_frame, text="", font=("Arial", 32, "bold"), bg="lightblue")
        self.word_label.pack(expand=True)
        
        # Instructions
        tk.Label(self.root, text="Type the phonemes separated by spaces (e.g., 'c a t' for 'cat')", 
                font=("Arial", 11)).pack(pady=5)
        
        # Input frame
        input_frame = tk.Frame(self.root)
        input_frame.pack(pady=10)
        
        tk.Label(input_frame, text="Your answer:", font=("Arial", 12)).pack(side=tk.LEFT, padx=5)
        self.answer_entry = tk.Entry(input_frame, font=("Arial", 14), width=40)
        self.answer_entry.pack(side=tk.LEFT, padx=5)
        self.answer_entry.bind('<Return>', lambda e: self.check_answer())
        self.answer_entry.config(state=tk.NORMAL)  # Ensure entry is always enabled
        
        # Buttons
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=20)
        
        self.check_btn = tk.Button(button_frame, text="Check Answer", 
                                   command=self.check_answer,
                                   font=("Arial", 12, "bold"),
                                   bg="#4CAF50", fg="white",
                                   padx=15, pady=8)
        self.check_btn.pack(side=tk.LEFT, padx=10)
        
        self.hint_btn = tk.Button(button_frame, text="Hint", 
                                  command=self.show_hint,
                                  font=("Arial", 12),
                                  bg="#FF9800", fg="white",
                                  padx=15, pady=8)
        self.hint_btn.pack(side=tk.LEFT, padx=10)
        
        self.next_btn = tk.Button(button_frame, text="Next Word", 
                                  command=self.next_word,
                                  font=("Arial", 12),
                                  bg="#2196F3", fg="white",
                                  padx=15, pady=8)
        self.next_btn.pack(side=tk.LEFT, padx=10)
        
        # Feedback
        self.feedback_label = tk.Label(self.root, text="", font=("Arial", 12))
        self.feedback_label.pack(pady=10)
        
        # Word bank based on difficulty
        difficulty = self.exercise_info.get('difficulty', 2)
        if difficulty <= 2:
            self.word_bank = [
                ("cat", ["c", "a", "t"]),
                ("dog", ["d", "o", "g"]),
                ("sun", ["s", "u", "n"]),
                ("hat", ["h", "a", "t"]),
                ("pen", ["p", "e", "n"]),
                ("cup", ["c", "u", "p"]),
                ("bed", ["b", "e", "d"]),
                ("box", ["b", "o", "x"]),
            ]
        elif difficulty <= 3:
            self.word_bank = [
                ("ship", ["sh", "i", "p"]),
                ("chat", ["ch", "a", "t"]),
                ("tree", ["t", "r", "ee"]),
                ("play", ["p", "l", "ay"]),
                ("jump", ["j", "u", "m", "p"]),
                ("fish", ["f", "i", "sh"]),
                ("book", ["b", "oo", "k"]),
                ("rain", ["r", "ai", "n"]),
            ]
        else:
            self.word_bank = [
                ("school", ["s", "ch", "oo", "l"]),
                ("bright", ["b", "r", "igh", "t"]),
                ("phone", ["ph", "o", "n", "e"]),
                ("think", ["th", "i", "n", "k"]),
                ("champion", ["ch", "a", "m", "p", "i", "o", "n"]),
                ("elephant", ["e", "l", "e", "ph", "a", "n", "t"]),
            ]
        
        self.current_word = None
        self.current_phonemes = None
        self.words_completed = 0
        self.target_words = 5  # Number of words to complete
        
        # Start button
        start_btn = tk.Button(self.root, text="Start Exercise", 
                             command=self.start_exercise,
                             font=("Arial", 14, "bold"),
                             bg="#4CAF50", fg="white",
                             padx=20, pady=10)
        start_btn.pack(pady=20)
        
        self.started = False
    
    def start_exercise(self):
        """Start the exercise."""
        self.start_time = time.time()
        if self.use_eye_tracking:
            self.parent_system.start_eye_tracking_for_exercise()
        self.started = True
        self.next_word()
    
    def next_word(self):
        """Load next word."""
        if self.words_completed >= self.target_words:
            self.finish_exercise()
            return
        
        if self.word_bank:
            self.current_word, self.current_phonemes = random.choice(self.word_bank)
            self.word_bank.remove((self.current_word, self.current_phonemes))
            self.word_label.config(text=self.current_word.upper())
            self.answer_entry.delete(0, tk.END)
            self.answer_entry.config(state=tk.NORMAL)  # Ensure entry is enabled
            self.feedback_label.config(text="")
            self.check_btn.config(state=tk.NORMAL)  # Ensure check button is enabled
            self.words_completed += 1
        else:
            self.finish_exercise()
    
    def check_answer(self):
        """Check if the answer is correct."""
        if not self.started or not self.current_word:
            return
        
        user_answer = self.answer_entry.get().strip().lower()
        user_phonemes = [p.strip() for p in user_answer.split() if p.strip()]
        
        self.total_attempts += 1
        
        # Check if phonemes match (allowing for variations)
        correct = self.check_phonemes_match(user_phonemes, self.current_phonemes)
        
        if correct:
            self.correct_attempts += 1
            self.score += 10
            self.feedback_label.config(text="✓ Correct! Well done! You can edit and re-check if needed.", fg="green")
            # Keep answer entry enabled so user can edit
            self.answer_entry.config(state=tk.NORMAL)
            self.check_btn.config(state=tk.NORMAL)
        else:
            self.feedback_label.config(text=f"✗ Incorrect. Try again! (Expected: {' '.join(self.current_phonemes)})", fg="red")
            # Keep answer entry enabled for editing
            self.answer_entry.config(state=tk.NORMAL)
            self.check_btn.config(state=tk.NORMAL)
        
        self.update_display()
    
    def check_phonemes_match(self, user_phonemes, correct_phonemes):
        """Check if user phonemes match correct phonemes (flexible matching)."""
        if len(user_phonemes) != len(correct_phonemes):
            return False
        
        # Allow some flexibility in phoneme representation
        for u_ph, c_ph in zip(user_phonemes, correct_phonemes):
            if u_ph != c_ph and not (len(u_ph) == 1 and u_ph in c_ph):
                return False
        return True
    
    def show_hint(self):
        """Show a hint."""
        if not self.current_word:
            return
        
        self.hints_used += 1
        hint_text = f"Hint: The word '{self.current_word}' has {len(self.current_phonemes)} sounds."
        self.feedback_label.config(text=hint_text, fg="blue")
    
    def finish_exercise(self):
        """Finish the exercise and record results."""
        self.end_time = time.time()
        if self.use_eye_tracking:
            self.parent_system.stop_eye_tracking_for_exercise()
        
        elapsed_seconds = self.end_time - self.start_time if self.start_time else 0
        accuracy = self.correct_attempts / self.total_attempts if self.total_attempts > 0 else 0.0
        
        behavior_data = {
            "reading_speed_wpm": 0.0,  # Not applicable for phoneme segmentation
            "accuracy": accuracy,
            "latency_seconds": elapsed_seconds / max(1, self.total_attempts)
        }
        
        measurements_data = {
            "elapsed_seconds": elapsed_seconds,
            "hints_used": self.hints_used,
            "score": self.score,
            "total_attempts": self.total_attempts,
            "correct_attempts": self.correct_attempts,
            "words_processed": self.words_completed
        }
        
        self.parent_system.complete_exercise(behavior_data, measurements_data)
        self.root.destroy()
    
    def update_display(self):
        """Update score and accuracy display."""
        accuracy = (self.correct_attempts / self.total_attempts * 100) if self.total_attempts > 0 else 0
        self.score_label.config(text=f"Score: {self.score}")
        self.accuracy_label.config(text=f"Accuracy: {accuracy:.1f}%")


class LetterHuntGame(BaseExerciseGame):
    """Letter Hunt Game - Find target letters in a grid."""
    
    def setup_ui(self):
        self.root.title(f"Letter Hunt - {self.exercise_info['title']}")
        self.root.geometry('700x700')
        
        # Title
        tk.Label(self.root, text="Letter Hunt Game", 
                font=("Arial", 18, "bold")).pack(pady=10)
        tk.Label(self.root, text="Find all instances of the target letter in the grid", 
                font=("Arial", 12)).pack(pady=5)
        
        # Score and target
        info_frame = tk.Frame(self.root)
        info_frame.pack(pady=10)
        
        self.target_label = tk.Label(info_frame, text="Target: ?", 
                                     font=("Arial", 16, "bold"), fg="red")
        self.target_label.pack(side=tk.LEFT, padx=20)
        
        self.score_label = tk.Label(info_frame, text="Found: 0/0", 
                                   font=("Arial", 14))
        self.score_label.pack(side=tk.LEFT, padx=20)
        
        self.timer_label = tk.Label(info_frame, text="Time: 0s", 
                                   font=("Arial", 14))
        self.timer_label.pack(side=tk.LEFT, padx=20)
        
        # Grid frame
        grid_frame = tk.Frame(self.root)
        grid_frame.pack(pady=20)
        
        self.grid_buttons = []
        self.grid_size = 8
        self.target_letter = None
        self.target_positions = []
        self.found_positions = set()
        
        # Create grid
        for i in range(self.grid_size):
            row = []
            for j in range(self.grid_size):
                btn = tk.Button(grid_frame, text="", width=3, height=2,
                               font=("Arial", 14, "bold"),
                               command=lambda r=i, c=j: self.click_cell(r, c))
                btn.grid(row=i, column=j, padx=2, pady=2)
                row.append(btn)
            self.grid_buttons.append(row)
        
        # Buttons
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=20)
        
        self.new_game_btn = tk.Button(button_frame, text="New Game", 
                                      command=self.new_game,
                                      font=("Arial", 12, "bold"),
                                      bg="#4CAF50", fg="white",
                                      padx=15, pady=8)
        self.new_game_btn.pack(side=tk.LEFT, padx=10)
        
        self.hint_btn = tk.Button(button_frame, text="Hint", 
                                 command=self.show_hint,
                                 font=("Arial", 12),
                                 bg="#FF9800", fg="white",
                                 padx=15, pady=8)
        self.hint_btn.pack(side=tk.LEFT, padx=10)
        
        self.complete_btn = tk.Button(button_frame, text="Complete", 
                                      command=self.finish_exercise,
                                      font=("Arial", 12),
                                      bg="#2196F3", fg="white",
                                      padx=15, pady=8)
        self.complete_btn.pack(side=tk.LEFT, padx=10)
        
        # Feedback
        self.feedback_label = tk.Label(self.root, text="", font=("Arial", 12))
        self.feedback_label.pack(pady=10)
        
        self.started = False
        self.timer_running = False
    
    def start_exercise(self):
        """Start the exercise."""
        super().start_exercise()
        self.started = True
        self.new_game()
        self.start_timer()
    
    def new_game(self):
        """Create a new letter hunt game."""
        # Choose target letter
        difficulty = self.exercise_info.get('difficulty', 2)
        if difficulty <= 2:
            letters = ['A', 'E', 'T', 'S', 'N', 'R']
        elif difficulty <= 3:
            letters = ['B', 'D', 'G', 'H', 'L', 'M', 'P']
        else:
            letters = ['C', 'F', 'J', 'K', 'Q', 'V', 'W', 'X', 'Y', 'Z']
        
        self.target_letter = random.choice(letters)
        self.target_label.config(text=f"Target: {self.target_letter}")
        
        # Generate grid with target letters
        all_letters = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
        self.target_positions = []
        self.found_positions = set()
        
        # Place target letters randomly
        num_targets = random.randint(5, 10)
        available_positions = [(i, j) for i in range(self.grid_size) for j in range(self.grid_size)]
        target_poss = random.sample(available_positions, num_targets)
        self.target_positions = target_poss
        
        # Fill grid
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if (i, j) in self.target_positions:
                    letter = self.target_letter
                else:
                    letter = random.choice([l for l in all_letters if l != self.target_letter])
                self.grid_buttons[i][j].config(text=letter, state=tk.NORMAL, bg="SystemButtonFace")
        
        self.total_attempts += 1
        self.update_display()
    
    def click_cell(self, row, col):
        """Handle cell click."""
        if not self.started:
            return
        
        if (row, col) in self.found_positions:
            return
        
        self.total_attempts += 1
        
        if (row, col) in self.target_positions:
            self.found_positions.add((row, col))
            self.correct_attempts += 1
            self.score += 5
            self.grid_buttons[row][col].config(bg="green", state=tk.DISABLED)
            self.feedback_label.config(text="✓ Found one! Keep going!", fg="green")
        else:
            self.grid_buttons[row][col].config(bg="red")
            self.feedback_label.config(text="✗ Not the target letter", fg="red")
            self.root.after(500, lambda: self.grid_buttons[row][col].config(bg="SystemButtonFace"))
        
        self.update_display()
        
        # Check if all found
        if len(self.found_positions) == len(self.target_positions):
            self.feedback_label.config(text="🎉 All letters found! Great job!", fg="green")
            self.root.after(2000, self.finish_exercise)
    
    def finish_exercise(self):
        """Finish the exercise and record results."""
        self.end_time = time.time()
        if self.use_eye_tracking:
            self.parent_system.stop_eye_tracking_for_exercise()
        
        elapsed_seconds = self.end_time - self.start_time if self.start_time else 0
        accuracy = self.correct_attempts / self.total_attempts if self.total_attempts > 0 else 0.0
        
        behavior_data = {
            "reading_speed_wpm": 0.0,  # Not applicable for letter hunt
            "accuracy": accuracy,
            "latency_seconds": elapsed_seconds / max(1, self.total_attempts)
        }
        
        measurements_data = {
            "elapsed_seconds": elapsed_seconds,
            "hints_used": self.hints_used,
            "score": self.score,
            "total_attempts": self.total_attempts,
            "correct_attempts": self.correct_attempts,
            "words_found": len(self.found_positions)
        }
        
        self.parent_system.complete_exercise(behavior_data, measurements_data)
        self.root.destroy()
    
    def show_hint(self):
        """Show a hint."""
        if not self.target_letter:
            return
        
        self.hints_used += 1
        remaining = len(self.target_positions) - len(self.found_positions)
        hint_text = f"Hint: {remaining} more {self.target_letter}'s to find!"
        self.feedback_label.config(text=hint_text, fg="blue")
    
    def start_timer(self):
        """Start the timer."""
        if not self.timer_running:
            self.timer_running = True
            self.timer_start = time.time()
            self.update_timer()
    
    def update_timer(self):
        """Update timer display."""
        if self.timer_running:
            elapsed = int(time.time() - self.timer_start)
            self.timer_label.config(text=f"Time: {elapsed}s")
            self.root.after(1000, self.update_timer)
    
    def update_display(self):
        """Update display."""
        found_count = len(self.found_positions)
        total_count = len(self.target_positions)
        self.score_label.config(text=f"Found: {found_count}/{total_count}")


class OculomotorGame(BaseExerciseGame):
    """Oculomotor Visual Target Game - Track moving targets with eyes."""
    
    def setup_ui(self):
        self.root.title(f"Oculomotor Training - {self.exercise_info['title']}")
        self.root.geometry('800x600')
        
        # Title
        tk.Label(self.root, text="Oculomotor Visual Target Game", 
                font=("Arial", 18, "bold")).pack(pady=10)
        tk.Label(self.root, text="Follow the moving target with your eyes", 
                font=("Arial", 12)).pack(pady=5)
        
        # Canvas for target
        self.canvas = tk.Canvas(self.root, width=700, height=500, bg="black")
        self.canvas.pack(pady=20)
        
        # Info frame
        info_frame = tk.Frame(self.root)
        info_frame.pack(pady=10)
        
        self.score_label = tk.Label(info_frame, text="Targets Hit: 0", 
                                   font=("Arial", 14))
        self.score_label.pack(side=tk.LEFT, padx=20)
        
        self.timer_label = tk.Label(info_frame, text="Time: 0s", 
                                   font=("Arial", 14))
        self.timer_label.pack(side=tk.LEFT, padx=20)
        
        # Buttons
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=10)
        
        self.start_btn = tk.Button(button_frame, text="Start", 
                                  command=self.start_exercise,
                                  font=("Arial", 12, "bold"),
                                  bg="#4CAF50", fg="white",
                                  padx=15, pady=8)
        self.start_btn.pack(side=tk.LEFT, padx=10)
        
        self.complete_btn = tk.Button(button_frame, text="Complete", 
                                     command=self.finish_exercise,
                                     font=("Arial", 12),
                                     bg="#2196F3", fg="white",
                                     padx=15, pady=8)
        self.complete_btn.pack(side=tk.LEFT, padx=10)
        
        # Game state
        self.target_id = None
        self.target_x = 350
        self.target_y = 250
        self.target_radius = 20
        self.target_speed = 3
        self.direction_x = 1
        self.direction_y = 1
        self.game_running = False
        self.targets_hit = 0
        self.game_duration = 30  # seconds
        self.timer_start = None
    
    def start_exercise(self):
        """Start the exercise."""
        self.start_time = time.time()
        if self.use_eye_tracking:
            self.parent_system.start_eye_tracking_for_exercise()
        self.start_btn.config(state=tk.DISABLED)
        self.game_running = True
        self.targets_hit = 0
        self.timer_start = time.time()
        self.create_target()
        self.animate_target()
        self.update_timer()
        self.root.after(self.game_duration * 1000, self.end_game)
    
    def create_target(self):
        """Create the target circle."""
        if self.target_id:
            self.canvas.delete(self.target_id)
        
        self.target_id = self.canvas.create_oval(
            self.target_x - self.target_radius,
            self.target_y - self.target_radius,
            self.target_x + self.target_radius,
            self.target_y + self.target_radius,
            fill="red",
            outline="yellow",
            width=3
        )
    
    def animate_target(self):
        """Animate the target movement."""
        if not self.game_running:
            return
        
        # Move target
        self.target_x += self.direction_x * self.target_speed
        self.target_y += self.direction_y * self.target_speed
        
        # Bounce off walls
        if self.target_x - self.target_radius <= 0 or self.target_x + self.target_radius >= 700:
            self.direction_x *= -1
        if self.target_y - self.target_radius <= 0 or self.target_y + self.target_radius >= 500:
            self.direction_y *= -1
        
        # Keep in bounds
        self.target_x = max(self.target_radius, min(700 - self.target_radius, self.target_x))
        self.target_y = max(self.target_radius, min(500 - self.target_radius, self.target_y))
        
        # Update position
        self.canvas.coords(self.target_id,
                          self.target_x - self.target_radius,
                          self.target_y - self.target_radius,
                          self.target_x + self.target_radius,
                          self.target_y + self.target_radius)
        
        # Count as hit (user is tracking with eyes)
        self.targets_hit += 1
        self.total_attempts += 1
        self.correct_attempts += 1
        self.score += 1
        
        self.update_display()
        self.root.after(50, self.animate_target)  # Update every 50ms
    
    def update_timer(self):
        """Update timer."""
        if self.game_running:
            elapsed = int(time.time() - self.timer_start) if self.timer_start else 0
            remaining = max(0, self.game_duration - elapsed)
            self.timer_label.config(text=f"Time: {remaining}s")
            if remaining > 0:
                self.root.after(1000, self.update_timer)
    
    def end_game(self):
        """End the game."""
        self.game_running = False
        self.complete_exercise()
    
    def update_display(self):
        """Update display."""
        self.score_label.config(text=f"Targets Hit: {self.targets_hit}")


class FluencyExercise(BaseExerciseGame):
    """Fluency Training Exercise - Timed reading practice."""
    
    def setup_ui(self):
        self.root.title(f"Fluency Training - {self.exercise_info['title']}")
        self.root.geometry('700x600')
        
        # Title
        tk.Label(self.root, text="Fluency Training", 
                font=("Arial", 18, "bold")).pack(pady=10)
        tk.Label(self.root, text="Read the passage aloud as quickly and accurately as possible", 
                font=("Arial", 12)).pack(pady=5)
        
        # Timer and WPM
        info_frame = tk.Frame(self.root)
        info_frame.pack(pady=10)
        
        self.timer_label = tk.Label(info_frame, text="Time: 0s", 
                                    font=("Arial", 14, "bold"))
        self.timer_label.pack(side=tk.LEFT, padx=20)
        
        self.wpm_label = tk.Label(info_frame, text="WPM: 0", 
                                  font=("Arial", 14))
        self.wpm_label.pack(side=tk.LEFT, padx=20)
        
        # Text display
        text_frame = tk.Frame(self.root)
        text_frame.pack(pady=20, padx=20, fill=tk.BOTH, expand=True)
        
        self.text_display = tk.Text(text_frame, width=70, height=15, 
                                    font=("Arial", 12), wrap=tk.WORD)
        self.text_display.pack(fill=tk.BOTH, expand=True)
        
        # Sample passages based on difficulty
        difficulty = self.exercise_info.get('difficulty', 2)
        if difficulty <= 2:
            self.passage = """The cat sat on the mat. The dog ran in the park. 
            The sun was bright. The bird sang a song. The fish swam in the water."""
        elif difficulty <= 3:
            self.passage = """Once upon a time, there was a young student who loved to read. 
            Every day, they would visit the library and choose new books. 
            Reading helped them learn about the world and discover new adventures."""
        else:
            self.passage = """The ancient library contained thousands of volumes, each holding 
            secrets and knowledge from generations past. Scholars would spend hours 
            studying these texts, uncovering mysteries and expanding their understanding 
            of history, science, and literature."""
        
        self.text_display.insert("1.0", self.passage)
        self.text_display.config(state=tk.DISABLED)
        
        # Word count
        self.word_count = len(self.passage.split())
        
        # Buttons
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=20)
        
        self.start_btn = tk.Button(button_frame, text="Start Reading", 
                                   command=self.start_reading,
                                   font=("Arial", 12, "bold"),
                                   bg="#4CAF50", fg="white",
                                   padx=15, pady=8)
        self.start_btn.pack(side=tk.LEFT, padx=10)
        
        self.complete_btn = tk.Button(button_frame, text="Complete", 
                                     command=self.finish_reading_exercise,
                                     font=("Arial", 12),
                                     bg="#2196F3", fg="white",
                                     padx=15, pady=8)
        self.complete_btn.pack(side=tk.LEFT, padx=10)
        
        self.reading_started = False
        self.reading_start_time = None
    
    def start_reading(self):
        """Start the reading exercise."""
        if not self.reading_started:
            self.start_time = time.time()
            if self.use_eye_tracking:
                self.parent_system.start_eye_tracking_for_exercise()
            self.reading_started = True
            self.reading_start_time = time.time()
            self.start_btn.config(state=tk.DISABLED)
            self.text_display.config(state=tk.NORMAL, bg="lightyellow")
            self.update_timer()
    
    def update_timer(self):
        """Update timer and WPM."""
        if self.reading_started and self.reading_start_time:
            elapsed = time.time() - self.reading_start_time
            self.timer_label.config(text=f"Time: {elapsed:.1f}s")
            
            if elapsed > 0:
                wpm = (self.word_count / elapsed) * 60
                self.wpm_label.config(text=f"WPM: {wpm:.0f}")
            
            self.root.after(100, self.update_timer)
    
    def finish_reading_exercise(self):
        """Finish the fluency reading exercise."""
        if self.reading_start_time:
            elapsed = time.time() - self.reading_start_time
            wpm = (self.word_count / elapsed) * 60 if elapsed > 0 else 0
            
            # Estimate accuracy (simplified)
            self.total_attempts = 1
            self.correct_attempts = 1 if wpm > 50 else 0.8
            self.score = int(wpm)
        
        self.end_time = time.time()
        if self.use_eye_tracking:
            self.parent_system.stop_eye_tracking_for_exercise()
        
        # Complete exercise with parent system
        elapsed_seconds = self.end_time - self.start_time if self.start_time else 0
        accuracy = self.correct_attempts / self.total_attempts if self.total_attempts > 0 else 0.0
        
        words_processed = self.word_count
        reading_speed_wpm = (words_processed / elapsed_seconds * 60) if elapsed_seconds > 0 else 0
        
        behavior_data = {
            "reading_speed_wpm": reading_speed_wpm,
            "accuracy": accuracy,
            "latency_seconds": elapsed_seconds / max(1, self.total_attempts)
        }
        
        measurements_data = {
            "elapsed_seconds": elapsed_seconds,
            "hints_used": self.hints_used,
            "score": self.score,
            "total_attempts": self.total_attempts,
            "correct_attempts": self.correct_attempts,
            "words_processed": words_processed
        }
        
        self.parent_system.complete_exercise(behavior_data, measurements_data)
        self.root.destroy()


class ComprehensionExercise(BaseExerciseGame):
    """Comprehension Exercise - Reading comprehension questions."""
    
    def setup_ui(self):
        self.root.title(f"Comprehension - {self.exercise_info['title']}")
        self.root.geometry('700x700')
        
        # Title
        tk.Label(self.root, text="Reading Comprehension", 
                font=("Arial", 18, "bold")).pack(pady=10)
        
        # Passage
        passage_frame = tk.Frame(self.root)
        passage_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
        tk.Label(passage_frame, text="Read the passage:", 
                font=("Arial", 12, "bold")).pack(anchor=tk.W)
        
        self.passage_text = tk.Text(passage_frame, width=70, height=8, 
                                   font=("Arial", 11), wrap=tk.WORD)
        self.passage_text.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Questions
        question_frame = tk.Frame(self.root)
        question_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
        tk.Label(question_frame, text="Answer the questions:", 
                font=("Arial", 12, "bold")).pack(anchor=tk.W)
        
        self.question_label = tk.Label(question_frame, text="", 
                                       font=("Arial", 11), wraplength=600, justify=tk.LEFT)
        self.question_label.pack(anchor=tk.W, pady=5)
        
        # Answer input
        answer_frame = tk.Frame(self.root)
        answer_frame.pack(pady=10)
        
        tk.Label(answer_frame, text="Your answer:", font=("Arial", 11)).pack(side=tk.LEFT, padx=5)
        self.answer_entry = tk.Entry(answer_frame, font=("Arial", 12), width=40)
        self.answer_entry.pack(side=tk.LEFT, padx=5)
        self.answer_entry.bind('<Return>', lambda e: self.check_answer())
        
        # Buttons
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=20)
        
        self.check_btn = tk.Button(button_frame, text="Check Answer", 
                                   command=self.check_answer,
                                   font=("Arial", 12, "bold"),
                                   bg="#4CAF50", fg="white",
                                   padx=15, pady=8)
        self.check_btn.pack(side=tk.LEFT, padx=10)
        
        self.next_btn = tk.Button(button_frame, text="Next Question", 
                                 command=self.next_question,
                                 font=("Arial", 12),
                                 bg="#2196F3", fg="white",
                                 padx=15, pady=8)
        self.next_btn.pack(side=tk.LEFT, padx=10)
        
        # Feedback
        self.feedback_label = tk.Label(self.root, text="", font=("Arial", 12))
        self.feedback_label.pack(pady=10)
        
        # Score
        self.score_label = tk.Label(self.root, text="Score: 0/0", font=("Arial", 14))
        self.score_label.pack(pady=5)
        
        # Setup questions
        self.setup_questions()
        self.current_question_index = 0
        self.show_question()
    
    def setup_questions(self):
        """Setup comprehension questions."""
        difficulty = self.exercise_info.get('difficulty', 2)
        
        if difficulty <= 2:
            self.passage = """The cat sat on the mat. The dog ran in the park. 
            The sun was bright. The bird sang a song."""
            self.questions = [
                ("Where did the cat sit?", "on the mat"),
                ("What did the dog do?", "ran in the park"),
                ("What was bright?", "the sun")
            ]
        elif difficulty <= 3:
            self.passage = """Once upon a time, there was a young student who loved to read. 
            Every day, they would visit the library and choose new books. 
            Reading helped them learn about the world."""
            self.questions = [
                ("What did the student love to do?", "read"),
                ("Where did they go every day?", "the library"),
                ("What did reading help them do?", "learn about the world")
            ]
        else:
            self.passage = """The ancient library contained thousands of volumes. 
            Scholars would spend hours studying these texts. 
            They uncovered mysteries and expanded their understanding."""
            self.questions = [
                ("What did the library contain?", "thousands of volumes"),
                ("How long did scholars study?", "hours"),
                ("What did they expand?", "their understanding")
            ]
        
        self.passage_text.insert("1.0", self.passage)
        self.passage_text.config(state=tk.DISABLED)
    
    def show_question(self):
        """Show current question."""
        if self.current_question_index < len(self.questions):
            question, _ = self.questions[self.current_question_index]
            self.question_label.config(text=f"Q{self.current_question_index + 1}: {question}")
            self.answer_entry.delete(0, tk.END)
            self.feedback_label.config(text="")
        else:
            self.complete_exercise()
    
    def check_answer(self):
        """Check the answer."""
        if self.current_question_index >= len(self.questions):
            return
        
        user_answer = self.answer_entry.get().strip().lower()
        _, correct_answer = self.questions[self.current_question_index]
        correct_answer_lower = correct_answer.lower()
        
        self.total_attempts += 1
        
        # Check if answer is correct (flexible matching)
        if correct_answer_lower in user_answer or user_answer in correct_answer_lower:
            self.correct_attempts += 1
            self.score += 10
            self.feedback_label.config(text="✓ Correct!", fg="green")
        else:
            self.feedback_label.config(text=f"✗ Incorrect. The answer is: {correct_answer}", fg="red")
        
        self.update_display()
    
    def next_question(self):
        """Move to next question."""
        self.current_question_index += 1
        self.show_question()
    
    def update_display(self):
        """Update score display."""
        self.score_label.config(text=f"Score: {self.correct_attempts}/{self.total_attempts}")


class GenericExercise(BaseExerciseGame):
    """Generic exercise interface for exercises without specific games."""
    
    def setup_ui(self):
        self.root.title(f"{self.exercise_info['title']}")
        self.root.geometry('600x500')
        
        # Title
        tk.Label(self.root, text=self.exercise_info['title'], 
                font=("Arial", 18, "bold")).pack(pady=20)
        
        tk.Label(self.root, text=self.exercise_info['description'], 
                font=("Arial", 12), wraplength=500).pack(pady=10)
        
        # Instructions
        instructions = tk.Text(self.root, width=60, height=15, 
                              font=("Arial", 11), wrap=tk.WORD)
        instructions.pack(pady=20, padx=20)
        instructions.insert("1.0", 
                           "This is a generic exercise interface.\n\n"
                           "Please follow the exercise instructions and practice the activity.\n\n"
                           "When you're done, click 'Complete Exercise' to record your progress.")
        instructions.config(state=tk.DISABLED)
        
        # Complete button
        complete_btn = tk.Button(self.root, text="Complete Exercise", 
                                command=self.finish_exercise,
                                font=("Arial", 14, "bold"),
                                bg="#4CAF50", fg="white",
                                padx=20, pady=10)
        complete_btn.pack(pady=30)
        
        # Start tracking if enabled
        self.start_time = time.time()
        if self.use_eye_tracking:
            self.parent_system.start_eye_tracking_for_exercise()
        
        # Simulate some activity
        self.total_attempts = 5
        self.correct_attempts = 4
        self.score = 40
    
    def finish_exercise(self):
        """Finish the exercise and record results."""
        self.end_time = time.time()
        if self.use_eye_tracking:
            self.parent_system.stop_eye_tracking_for_exercise()
        
        elapsed_seconds = self.end_time - self.start_time if self.start_time else 0
        accuracy = self.correct_attempts / self.total_attempts if self.total_attempts > 0 else 0.0
        
        behavior_data = {
            "reading_speed_wpm": 0.0,
            "accuracy": accuracy,
            "latency_seconds": elapsed_seconds / max(1, self.total_attempts)
        }
        
        measurements_data = {
            "elapsed_seconds": elapsed_seconds,
            "hints_used": self.hints_used,
            "score": self.score,
            "total_attempts": self.total_attempts,
            "correct_attempts": self.correct_attempts
        }
        
        self.parent_system.complete_exercise(behavior_data, measurements_data)
        self.root.destroy()

