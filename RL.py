
import os
import sqlite3
import json
import math
import time
import datetime
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

# Optional dashboard dependencies: imported lazily where needed
# import streamlit as st

############################################################
# Data Layer: SQLite schemas and helpers
############################################################

DB_PATH = os.environ.get(
    "ADAPTIVE_TUTOR_DB_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "adaptive_tutor.db"),
)
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")


def get_connection():
	return sqlite3.connect(DB_PATH)


def init_db():
	conn = get_connection()
	cur = conn.cursor()

	# Learners table
	cur.execute(
		"""
		CREATE TABLE IF NOT EXISTS learners (
			learner_id TEXT PRIMARY KEY,
			name TEXT,
			age INTEGER,
			grade TEXT,
			created_at TEXT
		)
		"""
	)

	# Exercises catalog
	cur.execute(
		"""
		CREATE TABLE IF NOT EXISTS exercises (
			exercise_id TEXT PRIMARY KEY,
			domain TEXT,            -- phonological, fluency, comprehension, oculomotor
			modality TEXT,          -- visual, audio, multi
			difficulty INTEGER,     -- 1..5
			title TEXT,
			description TEXT
		)
		"""
	)

	# Interactions: one row per recommendation/outcome
	cur.execute(
		"""
		CREATE TABLE IF NOT EXISTS interactions (
			id INTEGER PRIMARY KEY AUTOINCREMENT,
			learner_id TEXT,
			exercise_id TEXT,
			context_json TEXT,      -- feature vector and metadata at time of decision
			chosen INTEGER,         -- 1 if recommended/chosen, 0 if logged alternative
			reward REAL,            -- numeric reward
			behavior_json TEXT,     -- accuracy, latency, WPM, etc.
			eye_json TEXT,          -- fixation/saccade metrics, stability, regressions, etc.
			measurements_json TEXT, -- additional measurements like elapsed_seconds, hints_used, words_found
			created_at TEXT,
			FOREIGN KEY (learner_id) REFERENCES learners(learner_id),
			FOREIGN KEY (exercise_id) REFERENCES exercises(exercise_id)
		)
		"""
	)

	# Backward-compatible migration: add measurements_json if missing
	try:
		cur.execute("SELECT measurements_json FROM interactions LIMIT 1")
	except Exception:
		try:
			cur.execute("ALTER TABLE interactions ADD COLUMN measurements_json TEXT")
		except Exception:
			pass

	# LinUCB parameters per exercise (arm)
	cur.execute(
		"""
		CREATE TABLE IF NOT EXISTS linucb_params (
			exercise_id TEXT PRIMARY KEY,
			A_json TEXT,     -- dxd matrix
			b_json TEXT,     -- dx1 vector
			updated_at TEXT,
			FOREIGN KEY (exercise_id) REFERENCES exercises(exercise_id)
		)
		"""
	)

	# Learner mastery per domain
	cur.execute(
		"""
		CREATE TABLE IF NOT EXISTS mastery (
			learner_id TEXT,
			domain TEXT,
			level REAL,
			updated_at TEXT,
			PRIMARY KEY (learner_id, domain),
			FOREIGN KEY (learner_id) REFERENCES learners(learner_id)
		)
		"""
	)

	# Mastery history for tracking over time
	cur.execute(
		"""
		CREATE TABLE IF NOT EXISTS mastery_history (
			id INTEGER PRIMARY KEY AUTOINCREMENT,
			learner_id TEXT,
			domain TEXT,
			level REAL,
			created_at TEXT,
			FOREIGN KEY (learner_id) REFERENCES learners(learner_id)
		)
		"""
	)

	conn.commit()
	conn.close()

	# Ensure logs directory exists
	os.makedirs(LOG_DIR, exist_ok=True)


############################################################
# Exercise Catalog
############################################################

@dataclass
class Exercise:
	exercise_id: str
	domain: str
	modality: str
	difficulty: int
	title: str
	description: str


DEFAULT_EXERCISES: List[Exercise] = [
	Exercise("PHONO_1_EASY", "phonological", "audio", 1, "Phoneme Blending Basics", "Blend simple CVC sounds to form words."),
	Exercise("PHONO_3_MED", "phonological", "audio", 3, "Phoneme Manipulation", "Add/remove phonemes to change words."),
	Exercise("PHONO_5_HARD", "phonological", "audio", 5, "Rapid Phoneme Switching", "Quickly switch target phonemes within words."),
	Exercise("PHONO_2_MINIMAL_PAIRS", "phonological", "audio", 2, "Minimal Pairs", "Discriminate /p/ vs /b/, /t/ vs /d/ in words."),
	Exercise("PHONO_4_NONWORDS", "phonological", "audio", 4, "Nonword Decoding", "Read pronounceable nonwords to strengthen decoding."),
	Exercise("PHONO_2_LETTER_HUNT", "phonological", "game", 2, "Letter Hunt", "Find target letters quickly in a grid (visual scanning)."),
	Exercise("PHONO_3_SEGMENT_TILES", "phonological", "game", 3, "Phoneme Segmentation Tiles", "Segment spoken word into phoneme tiles in order."),
	Exercise("PHONO_5_BLENDING_BOARD", "phonological", "game", 5, "Blending Board", "Blend phoneme tiles to form multisyllabic words."),
	Exercise("FLU_1_EASY", "fluency", "visual", 1, "Timed Word Lists", "Read high-frequency word lists quickly."),
	Exercise("FLU_3_MED", "fluency", "visual", 3, "Phrase Sprint", "Read short phrases at pace with accuracy."),
	Exercise("FLU_5_HARD", "fluency", "visual", 5, "Passage Fluency", "Timed passage reading with comprehension checks."),
	Exercise("FLU_2_CHUNKING", "fluency", "visual", 2, "Chunking Practice", "Group words into meaningful chunks to build speed."),
	Exercise("FLU_4_PROSODY", "fluency", "multi", 4, "Prosody Coach", "Read aloud with intonation and pacing guidance."),
	Exercise("FLU_2_SENTENCE_STRIPS", "fluency", "visual", 2, "Sentence Strips", "Timed connected-text at sentence level with pacing cues."),
	Exercise("FLU_4_PARAGRAPH_DRILL", "fluency", "visual", 4, "Paragraph Drill", "Timed multi-paragraph fluency with rate targets."),
	Exercise("COMP_1_EASY", "comprehension", "multi", 1, "Main Idea", "Identify the main idea of short texts."),
	Exercise("COMP_3_MED", "comprehension", "multi", 3, "Inference Builder", "Answer inference questions from paragraphs."),
	Exercise("COMP_5_HARD", "comprehension", "multi", 5, "Multi-step Reasoning", "Synthesize across multiple paragraphs."),
	Exercise("COMP_2_VOCAB", "comprehension", "visual", 2, "Vocabulary in Context", "Select word meanings from context clues."),
	Exercise("COMP_4_SYNTHESIS", "comprehension", "multi", 4, "Evidence Synthesis", "Cite evidence for answers across sentences."),
	Exercise("COMP_2_SEQUENCE", "comprehension", "visual", 2, "Sequence Builder", "Arrange sentences to reconstruct coherent narrative."),
	Exercise("COMP_4_CAUSE_EFFECT", "comprehension", "visual", 4, "Cause-Effect Mapper", "Map causal links between events in a passage."),
	Exercise("OCU_1_EASY", "oculomotor", "visual", 1, "Smooth Pursuit", "Track moving target with eyes smoothly."),
	Exercise("OCU_3_MED", "oculomotor", "visual", 3, "Saccade Jumps", "Jump eyes between fixed targets quickly."),
	Exercise("OCU_5_HARD", "oculomotor", "visual", 5, "Anti-saccade Control", "Suppress reflexive saccades; look opposite."),
	Exercise("OCU_2_L_R_SWEEP", "oculomotor", "visual", 2, "Left-Right Sweep", "Make rhythmic horizontal saccades across markers."),
	Exercise("OCU_4_REGRESSION_CTRL", "oculomotor", "visual", 4, "Regression Control", "Reduce backward saccades with guided pacing."),
	# New interactive word puzzle (phonological awareness)
	Exercise("PHONO_3_WORD_PUZZLE", "phonological", "game", 3, "Word Puzzle", "Form target words from a letter grid to strengthen phonological processing."),
]


def seed_exercises_if_needed():
	conn = get_connection()
	cur = conn.cursor()
	# Upsert all default exercises to ensure new ones are added over time
	for e in DEFAULT_EXERCISES:
		cur.execute(
			"INSERT OR REPLACE INTO exercises (exercise_id, domain, modality, difficulty, title, description) VALUES (?, ?, ?, ?, ?, ?)",
			(e.exercise_id, e.domain, e.modality, e.difficulty, e.title, e.description),
		)
	conn.commit()
	conn.close()


############################################################
# Context Builder: features from eye-tracking + behavior
############################################################

# Feature order (d dimensions) used by LinUCB
CONTEXT_FEATURES = [
	"bias",                       # intercept
	"reading_speed_wpm",          # words per minute
	"accuracy",                   # proportion correct (0..1)
	"latency_seconds",            # response latency
	"fixation_duration_mean_s",   # from eye(1).py features
	"fixation_duration_std_s",
	"fixations_per_word",
	"saccades_per_word",
	"regression_rate",           # optional; default 0
	"gaze_stability",            # optional; default 0
	"mastery_phonological",
	"mastery_fluency",
	"mastery_comprehension",
	"mastery_oculomotor",
	"session_index",
]

def build_context(behavior: Dict[str, Any], eye: Dict[str, Any]) -> np.ndarray:
	# Safe getters with defaults
	reading_speed_wpm = float(behavior.get("reading_speed_wpm", 0.0))
	accuracy = float(behavior.get("accuracy", 0.0))
	latency_seconds = float(behavior.get("latency_seconds", 0.0))
	fixation_duration_mean_s = float(eye.get("duration_ms_mean", 0.0))
	fixation_duration_std_s = float(eye.get("duration_ms_std", 0.0))
	fixations_per_word = float(eye.get("n_fix_mean", 0.0))
	saccades_per_word = float(eye.get("n_sacc_trial_mean", 0.0))
	regression_rate = float(eye.get("regression_rate", 0.0))
	gaze_stability = float(eye.get("gaze_stability", 0.0))

	features = np.array([
		1.0,
		reading_speed_wpm,
		accuracy,
		latency_seconds,
		fixation_duration_mean_s,
		fixation_duration_std_s,
		fixations_per_word,
		saccades_per_word,
		regression_rate,
		gaze_stability,
		float(behavior.get("mastery_phonological", 0.0)),
		float(behavior.get("mastery_fluency", 0.0)),
		float(behavior.get("mastery_comprehension", 0.0)),
		float(behavior.get("mastery_oculomotor", 0.0)),
		float(behavior.get("session_index", 0.0)),
	], dtype=float)
	return features


############################################################
# Reward Function
############################################################

# Weighted combination of improvements and absolute performance
REWARD_WEIGHTS = {
	"delta_accuracy": 2.0,
	"delta_speed_wpm": 0.02,       # small per-WPM credit
	"delta_latency": -0.2,         # penalize slower responses
	"delta_fixation_mean": -0.5,   # penalize longer fixations
	"delta_fixation_std": -0.2,    # penalize unstable fixations
	"delta_regressions": -1.0,     # penalize regressions
	"absolute_accuracy": 1.0,
	"absolute_speed_wpm": 0.01,
}


def compute_reward(prev_behavior: Optional[Dict[str, Any]], prev_eye: Optional[Dict[str, Any]],
					curr_behavior: Dict[str, Any], curr_eye: Dict[str, Any]) -> float:
	# Deltas (prev may be None)
	def get_delta(key: str, default: float = 0.0):
		prev_val = float(prev_behavior.get(key, default)) if prev_behavior else 0.0
		curr_val = float(curr_behavior.get(key, default))
		return curr_val - prev_val

	delta_accuracy = get_delta("accuracy")
	delta_speed = get_delta("reading_speed_wpm")
	delta_latency = get_delta("latency_seconds")

	prev_fix_mean = float(prev_eye.get("duration_ms_mean", 0.0)) if prev_eye else 0.0
	curr_fix_mean = float(curr_eye.get("duration_ms_mean", 0.0))
	delta_fix_mean = curr_fix_mean - prev_fix_mean

	prev_fix_std = float(prev_eye.get("duration_ms_std", 0.0)) if prev_eye else 0.0
	curr_fix_std = float(curr_eye.get("duration_ms_std", 0.0))
	delta_fix_std = curr_fix_std - prev_fix_std

	prev_reg = float(prev_eye.get("regression_rate", 0.0)) if prev_eye else 0.0
	curr_reg = float(curr_eye.get("regression_rate", 0.0))
	delta_reg = curr_reg - prev_reg

	absolute_accuracy = float(curr_behavior.get("accuracy", 0.0))
	absolute_speed = float(curr_behavior.get("reading_speed_wpm", 0.0))

	reward = (
		REWARD_WEIGHTS["delta_accuracy"] * delta_accuracy
		+ REWARD_WEIGHTS["delta_speed_wpm"] * delta_speed
		+ REWARD_WEIGHTS["delta_latency"] * delta_latency
		+ REWARD_WEIGHTS["delta_fixation_mean"] * delta_fix_mean
		+ REWARD_WEIGHTS["delta_fixation_std"] * delta_fix_std
		+ REWARD_WEIGHTS["delta_regressions"] * delta_reg
		+ REWARD_WEIGHTS["absolute_accuracy"] * absolute_accuracy
		+ REWARD_WEIGHTS["absolute_speed_wpm"] * absolute_speed
	)
	return float(reward)


############################################################
# LinUCB Policy (per exercise/arm)
############################################################

class LinUCB:
	def __init__(self, d: int, alpha: float = 1.0):
		self.d = d
		self.alpha = float(alpha)
		self.A = np.eye(d)
		self.b = np.zeros((d, 1))

	def select_ucb(self, x: np.ndarray) -> float:
		A_inv = np.linalg.inv(self.A)
		theta = A_inv @ self.b  # dx1
		x_col = x.reshape(-1, 1)
		mean = float((theta.T @ x_col).item())
		uncertainty = float(math.sqrt((x_col.T @ A_inv @ x_col).item()))
		return mean + self.alpha * uncertainty

	def update(self, x: np.ndarray, reward: float):
		x_col = x.reshape(-1, 1)
		self.A = self.A + x_col @ x_col.T
		self.b = self.b + reward * x_col

	def serialize(self) -> Tuple[str, str]:
		return json.dumps(self.A.tolist()), json.dumps(self.b.tolist())

	@staticmethod
	def deserialize(d: int, A_json: Optional[str], b_json: Optional[str]) -> "LinUCB":
		inst = LinUCB(d)
		if A_json and b_json:
			inst.A = np.array(json.loads(A_json), dtype=float)
			inst.b = np.array(json.loads(b_json), dtype=float)
		return inst


############################################################
# API: register learner, recommend, record outcome
############################################################

def register_learner(learner_id: str, name: str, age: Optional[int] = None, grade: Optional[str] = None):
	init_db()
	seed_exercises_if_needed()
	conn = get_connection()
	cur = conn.cursor()
	cur.execute(
		"INSERT OR REPLACE INTO learners (learner_id, name, age, grade, created_at) VALUES (?, ?, ?, ?, ?)",
		(learner_id, name, age, grade, datetime.datetime.utcnow().isoformat()),
	)
	conn.commit()
	conn.close()

	# Initialize mastery levels if missing
	conn = get_connection()
	cur = conn.cursor()
	for domain in ["phonological", "fluency", "comprehension", "oculomotor"]:
		cur.execute("INSERT OR IGNORE INTO mastery (learner_id, domain, level, updated_at) VALUES (?, ?, ?, ?)", (
			learner_id, domain, 0.2, datetime.datetime.utcnow().isoformat()
		))
	conn.commit()
	conn.close()


def list_exercises(filters: Optional[Dict[str, Any]] = None) -> List[Exercise]:
	conn = get_connection()
	cur = conn.cursor()
	query = "SELECT exercise_id, domain, modality, difficulty, title, description FROM exercises"
	params: List[Any] = []
	if filters:
		clauses = []
		for key in ["domain", "modality", "difficulty"]:
			if key in filters:
				clauses.append(f"{key} = ?")
				params.append(filters[key])
		if clauses:
			query += " WHERE " + " AND ".join(clauses)
	cur.execute(query, params)
	rows = cur.fetchall()
	conn.close()
	return [Exercise(*row) for row in rows]


def _get_mastery_snapshot(learner_id: str) -> Dict[str, float]:
	conn = get_connection()
	cur = conn.cursor()
	cur.execute("SELECT domain, level FROM mastery WHERE learner_id = ?", (learner_id,))
	rows = cur.fetchall()
	conn.close()
	levels = {"phonological": 0.0, "fluency": 0.0, "comprehension": 0.0, "oculomotor": 0.0}
	for d, l in rows:
		levels[d] = float(l)
	return levels


def _count_sessions(learner_id: str) -> int:
	conn = get_connection()
	cur = conn.cursor()
	cur.execute("SELECT COUNT(*) FROM interactions WHERE learner_id = ?", (learner_id,))
	count = cur.fetchone()[0]
	conn.close()
	return int(count)


def _load_linucb_for_exercise(exercise_id: str) -> LinUCB:
	conn = get_connection()
	cur = conn.cursor()
	cur.execute("SELECT A_json, b_json FROM linucb_params WHERE exercise_id = ?", (exercise_id,))
	row = cur.fetchone()
	conn.close()
	A_json, b_json = (row[0], row[1]) if row else (None, None)
	policy = LinUCB.deserialize(d=len(CONTEXT_FEATURES), A_json=A_json, b_json=b_json)
	# Guard against dimension drift: reset if shapes mismatch
	if policy.A.shape != (len(CONTEXT_FEATURES), len(CONTEXT_FEATURES)) or policy.b.shape != (len(CONTEXT_FEATURES), 1):
		policy = LinUCB(d=len(CONTEXT_FEATURES))
	return policy


def _save_linucb_for_exercise(exercise_id: str, policy: LinUCB):
	A_json, b_json = policy.serialize()
	conn = get_connection()
	cur = conn.cursor()
	cur.execute(
		"INSERT OR REPLACE INTO linucb_params (exercise_id, A_json, b_json, updated_at) VALUES (?, ?, ?, ?)",
		(exercise_id, A_json, b_json, datetime.datetime.utcnow().isoformat()),
	)
	conn.commit()
	conn.close()


def get_recommendation(learner_id: str,
                        behavior: Dict[str, Any],
                        eye: Dict[str, Any],
                        candidate_filters: Optional[Dict[str, Any]] = None,
                        alpha: float = 1.0,
                        exclude_exercise_ids: Optional[List[str]] = None,
                        exclude_title_keywords: Optional[List[str]] = None) -> Dict[str, Any]:
	"""Return best exercise given current context via LinUCB over arms."""
	init_db()
	seed_exercises_if_needed()
	# Enrich behavior with mastery + session count for context
	levels = _get_mastery_snapshot(learner_id)
	behavior = dict(behavior or {})
	behavior.update({
		"mastery_phonological": levels.get("phonological", 0.0),
		"mastery_fluency": levels.get("fluency", 0.0),
		"mastery_comprehension": levels.get("comprehension", 0.0),
		"mastery_oculomotor": levels.get("oculomotor", 0.0),
		"session_index": float(_count_sessions(learner_id)),
	})
	context = build_context(behavior, eye)
	# Default: prefer reading-focused exercises unless a modality/domain filter is provided
	filters = dict(candidate_filters or {})
	# If domain not specified, avoid pure oculomotor by default
	if "domain" not in filters:
		all_candidates = list_exercises(None)
		candidates = [c for c in all_candidates if c.domain in ["phonological", "fluency", "comprehension"]]
		if not candidates:  # fallback
			candidates = all_candidates
	else:
		candidates = list_exercises(filters)
	# Exclude specific exercises if requested
	if exclude_exercise_ids:
		exclude_set = set(exclude_exercise_ids)
		candidates = [c for c in candidates if c.exercise_id not in exclude_set]
	if exclude_title_keywords:
		kws = [k.lower() for k in exclude_title_keywords]
		candidates = [c for c in candidates if not any(k in c.title.lower() for k in kws)]
	if not candidates:
		raise ValueError("No exercises available with the provided filters.")

	# Compute target difficulty based on mastery and recent performance
	def _recent_perf(learner: str, domain_hint: Optional[str]) -> Tuple[float, float]:
		conn_r = get_connection()
		cur_r = conn_r.cursor()
		if domain_hint:
			cur_r.execute(
				"""
				SELECT behavior_json FROM interactions i
				JOIN exercises e ON i.exercise_id = e.exercise_id
				WHERE i.learner_id = ? AND e.domain = ? AND i.behavior_json IS NOT NULL
				ORDER BY i.id DESC LIMIT 5
				""",
				(learner, domain_hint),
			)
		else:
			cur_r.execute(
				"""
				SELECT behavior_json FROM interactions
				WHERE learner_id = ? AND behavior_json IS NOT NULL
				ORDER BY id DESC LIMIT 5
				""",
				(learner,),
			)
		rows_r = cur_r.fetchall()
		conn_r.close()
		accs, lats = [], []
		for r in rows_r:
			try:
				bj = json.loads(r[0]) if r and r[0] else {}
				if "accuracy" in bj:
					accs.append(float(bj.get("accuracy", 0.0)))
				if "latency_seconds" in bj:
					lats.append(float(bj.get("latency_seconds", 0.0)))
			except Exception:
				pass
		return (float(np.mean(accs)) if accs else 0.0, float(np.mean(lats)) if lats else 0.0)

	def _recent_meas(learner: str, domain_hint: Optional[str]) -> Tuple[float, float]:
		"""Average of elapsed_seconds and hints_used from recent interactions."""
		conn_m = get_connection()
		cur_m = conn_m.cursor()
		if domain_hint:
			cur_m.execute(
				"""
				SELECT i.measurements_json FROM interactions i
				JOIN exercises e ON i.exercise_id = e.exercise_id
				WHERE i.learner_id = ? AND e.domain = ? AND i.measurements_json IS NOT NULL
				ORDER BY i.id DESC LIMIT 5
				""",
				(learner, domain_hint),
			)
		else:
			cur_m.execute(
				"""
				SELECT measurements_json FROM interactions
				WHERE learner_id = ? AND measurements_json IS NOT NULL
				ORDER BY id DESC LIMIT 5
				""",
				(learner,),
			)
		rows_m = cur_m.fetchall()
		conn_m.close()
		elapsed_vals, hints_vals = [], []
		for r in rows_m:
			try:
				mj = json.loads(r[0]) if r and r[0] else {}
				if "elapsed_seconds" in mj:
					elapsed_vals.append(float(mj.get("elapsed_seconds", 0.0)))
				if "hints_used" in mj:
					hints_vals.append(float(mj.get("hints_used", 0.0)))
			except Exception:
				pass
		return (
			float(np.mean(elapsed_vals)) if elapsed_vals else 0.0,
			float(np.mean(hints_vals)) if hints_vals else 0.0,
		)

	# Determine a domain hint to set difficulty target
	domain_hint = filters.get("domain") if filters.get("domain") else None
	if not domain_hint and candidates:
		# use domain of most common candidate
		domain_hint = candidates[0].domain
	levels_map = {
		"phonological": behavior.get("mastery_phonological", 0.0),
		"fluency": behavior.get("mastery_fluency", 0.0),
		"comprehension": behavior.get("mastery_comprehension", 0.0),
		"oculomotor": behavior.get("mastery_oculomotor", 0.0),
	}
	base_mastery = float(levels_map.get(domain_hint, 0.0)) if domain_hint else float(np.mean(list(levels_map.values())))
	target_difficulty = int(max(1, min(5, round(1 + 4 * base_mastery))))
	avg_acc, avg_lat = _recent_perf(learner_id, domain_hint)
	avg_elapsed, avg_hints = _recent_meas(learner_id, domain_hint)
	# Behavior-based tuning
	if avg_acc >= 0.85 and (avg_lat == 0.0 or avg_lat <= 0.9):
		target_difficulty = min(5, target_difficulty + 1)
	elif avg_acc <= 0.45 or (avg_lat > 0.0 and avg_lat >= 2.5):
		target_difficulty = max(1, target_difficulty - 1)
	# Measurement-based gentle tuning
	if avg_elapsed > 100.0 or avg_hints >= 3.0:
		target_difficulty = max(1, target_difficulty - 1)
	elif 0.0 < avg_elapsed < 30.0 and avg_hints == 0.0 and avg_acc >= 0.8:
		target_difficulty = min(5, target_difficulty + 1)

	# Strongly consider the most recent interaction for quick downshift on poor performance
	try:
		conn_l = get_connection()
		cur_l = conn_l.cursor()
		if domain_hint:
			cur_l.execute(
				"""
				SELECT i.behavior_json, i.measurements_json FROM interactions i
				JOIN exercises e ON i.exercise_id = e.exercise_id
				WHERE i.learner_id = ? AND e.domain = ?
				ORDER BY i.id DESC LIMIT 1
				""",
				(learner_id, domain_hint),
			)
		else:
			cur_l.execute(
				"""
				SELECT behavior_json, measurements_json FROM interactions
				WHERE learner_id = ?
				ORDER BY id DESC LIMIT 1
				""",
				(learner_id,),
			)
		last_row = cur_l.fetchone()
		conn_l.close()
		if last_row:
			bj = json.loads(last_row[0]) if last_row[0] else {}
			mj = json.loads(last_row[1]) if len(last_row) > 1 and last_row[1] else {}
			last_acc = float(bj.get("accuracy", 0.0)) if bj else 0.0
			last_lat = float(bj.get("latency_seconds", 0.0)) if bj else 0.0
			last_elapsed = float(mj.get("elapsed_seconds", 0.0)) if mj else 0.0
			last_hints = float(mj.get("hints_used", 0.0)) if mj else 0.0
			if (last_acc <= 0.4) or (last_lat >= 2.5) or (last_elapsed >= 120.0) or (last_hints >= 4.0):
				target_difficulty = max(1, target_difficulty - 1)
	except Exception:
		pass

	# Narrow candidates by difficulty band around target
	candidates = [c for c in candidates if abs(int(c.difficulty) - target_difficulty) <= 1] or candidates

	# Randomize evaluation order slightly to avoid deterministic ties early on
	import random as _random
	_random.shuffle(candidates)
	best_score = -1e18
	best_ex = None
	for ex in candidates:
		policy = _load_linucb_for_exercise(ex.exercise_id)
		policy.alpha = float(alpha)
		score = policy.select_ucb(context)
		# Add a small bias for closeness to target difficulty
		score -= 0.5 * abs(int(ex.difficulty) - target_difficulty)
		if score > best_score:
			best_score = score
			best_ex = ex

	# Log interaction (chosen, reward unknown yet)
	conn = get_connection()
	cur = conn.cursor()
	cur.execute(
		"INSERT INTO interactions (learner_id, exercise_id, context_json, chosen, reward, behavior_json, eye_json, measurements_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
		(
			learner_id,
			best_ex.exercise_id,
			json.dumps({"features": context.tolist(), "feature_names": CONTEXT_FEATURES}),
			1,
			none_or_float(None),
			json.dumps(behavior),
			json.dumps(eye),
			json.dumps({}),
			datetime.datetime.utcnow().isoformat(),
		),
	)
	conn.commit()
	last_id = cur.lastrowid
	conn.close()

	return {
		"recommendation_id": last_id,
		"exercise": asdict(best_ex),
		"score": best_score,
		"context_features": context.tolist(),
		"feature_names": CONTEXT_FEATURES,
	}


def none_or_float(val: Optional[float]) -> Optional[float]:
	return None if val is None else float(val)


def _fetch_last_interaction(interaction_id: int) -> Dict[str, Any]:
	conn = get_connection()
	cur = conn.cursor()
	cur.execute("SELECT id, learner_id, exercise_id, context_json, behavior_json, eye_json, measurements_json FROM interactions WHERE id = ?", (interaction_id,))
	row = cur.fetchone()
	conn.close()
	if not row:
		raise ValueError("interaction_id not found")
	return {
		"id": row[0],
		"learner_id": row[1],
		"exercise_id": row[2],
		"context": json.loads(row[3]) if row[3] else {},
		"behavior": json.loads(row[4]) if row[4] else {},
		"eye": json.loads(row[5]) if row[5] else {},
		"measurements": json.loads(row[6]) if len(row) > 6 and row[6] else {},
	}


def record_outcome(recommendation_id: int,
				curr_behavior: Dict[str, Any],
				curr_eye: Dict[str, Any],
				measurements: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
	"""After learner completes exercise, record behavioral and eye outcomes, compute reward, and update LinUCB arm."""
	prev = _fetch_last_interaction(recommendation_id)
	# Compute reward vs previous (context-time) logs
	reward = compute_reward(prev_behavior=prev.get("behavior"), prev_eye=prev.get("eye"),
						 curr_behavior=curr_behavior, curr_eye=curr_eye)

	# Update policy for the arm
	context_array = np.array(prev.get("context", {}).get("features", []), dtype=float)
	if context_array.size != len(CONTEXT_FEATURES):
		# Rebuild from current for safety
		context_array = build_context(curr_behavior, curr_eye)
	policy = _load_linucb_for_exercise(prev["exercise_id"])
	policy.update(context_array, reward)
	_save_linucb_for_exercise(prev["exercise_id"], policy)

	# Update mastery levels based on domain exercised and outcomes
	conn = get_connection()
	cur = conn.cursor()
	# Fetch exercise domain
	cur.execute("SELECT domain FROM exercises WHERE exercise_id = ?", (prev["exercise_id"],))
	row = cur.fetchone()
	if row:
		domain = row[0]
		# Simple mastery delta: accuracy contributes positively, high latency penalizes, reward also factors in
		acc = float(curr_behavior.get("accuracy", 0.0))
		lat = float(curr_behavior.get("latency_seconds", 0.0))
		delta = 0.1 * acc - 0.02 * lat + 0.05 * float(reward)
		# Clamp small updates
		if delta > 0.2:
			delta = 0.2
		if delta < -0.2:
			delta = -0.2
		cur.execute("SELECT level FROM mastery WHERE learner_id = ? AND domain = ?", (prev["learner_id"], domain))
		mrow = cur.fetchone()
		level = float(mrow[0]) if mrow else 0.2
		new_level = max(0.0, min(1.0, level + delta))
		cur.execute("INSERT OR REPLACE INTO mastery (learner_id, domain, level, updated_at) VALUES (?, ?, ?, ?)", (
			prev["learner_id"], domain, new_level, datetime.datetime.utcnow().isoformat()
		))
		# Insert history
		cur.execute("INSERT INTO mastery_history (learner_id, domain, level, created_at) VALUES (?, ?, ?, ?)", (
			prev["learner_id"], domain, new_level, datetime.datetime.utcnow().isoformat()
		))
		conn.commit()
	conn.close()

	# Update interaction row with reward and outcomes
	conn = get_connection()
	cur = conn.cursor()
	cur.execute(
		"UPDATE interactions SET reward = ?, behavior_json = ?, eye_json = ?, measurements_json = ? WHERE id = ?",
		(
			float(reward),
			json.dumps(curr_behavior),
			json.dumps(curr_eye),
			json.dumps(measurements or {}),
			recommendation_id,
		),
	)
	conn.commit()
	conn.close()

	return {
		"reward": float(reward),
		"exercise_id": prev["exercise_id"],
		"learner_id": prev["learner_id"],
	}


############################################################
# Dashboard (optional): Streamlit app launcher
############################################################

def run_dashboard():
	"""
	Launch a Streamlit dashboard to visualize progress.
	Run: streamlit run RL.py -- --dashboard
	"""
	try:
		import pandas as pd  # type: ignore
		import streamlit as st  # type: ignore
	except Exception:
		print("Streamlit or pandas not installed. Install with: pip install streamlit pandas")
		return

	init_db()
	seed_exercises_if_needed()

	st.set_page_config(page_title="Adaptive Reading Tutor", layout="wide")
	st.title("Adaptive Reading Tutor Dashboard")

	conn = get_connection()
	df_inter = pd.read_sql_query("SELECT * FROM interactions", conn)
	df_ex = pd.read_sql_query("SELECT * FROM exercises", conn)
	conn.close()

	if df_inter.empty:
		st.info("No interactions logged yet.")
		return

	# Derived columns for display
	def parse_json(col):
		try:
			return df_inter[col].apply(lambda s: json.loads(s) if isinstance(s, str) and s else {})
		except Exception:
			return [{} for _ in range(len(df_inter))]

	df_inter["behavior_dict"] = parse_json("behavior_json")
	df_inter["eye_dict"] = parse_json("eye_json")

	st.sidebar.header("Filters")
	learner_ids = ["All"] + sorted(df_inter["learner_id"].dropna().unique().tolist())
	selected_learner = st.sidebar.selectbox("Learner", learner_ids)

	if selected_learner != "All":
		df_inter = df_inter[df_inter["learner_id"] == selected_learner]

	st.subheader("Outcomes over time")
	if not df_inter.empty:
		# Behavior plots
		beh_keys = ["accuracy", "reading_speed_wpm", "latency_seconds"]
		for key in beh_keys:
			series = df_inter["behavior_dict"].apply(lambda d: d.get(key, None))
			st.line_chart(series, height=200)

		st.subheader("Eye-movement metrics")
		eye_keys = ["duration_ms_mean", "duration_ms_std", "n_fix_mean", "n_sacc_trial_mean"]
		for key in eye_keys:
			series = df_inter["eye_dict"].apply(lambda d: d.get(key, None))
			st.line_chart(series, height=200)

		st.subheader("Rewards")
		st.line_chart(df_inter["reward"], height=200)

	st.subheader("Mastery over time")
	conn = get_connection()
	df_m = pd.read_sql_query("SELECT * FROM mastery_history", conn)
	conn.close()
	if not df_m.empty:
		for domain in ["phonological", "fluency", "comprehension", "oculomotor"]:
			series = df_m[df_m["domain"] == domain]["level"].reset_index(drop=True)
			st.line_chart(series, height=160)

	st.subheader("Exercise mix")
	mix = df_inter.groupby("exercise_id").size().reset_index(name="count")
	st.dataframe(mix.merge(df_ex, on="exercise_id", how="left"))


############################################################
# CLI Entrypoints
############################################################

def print_summary(learner_id: Optional[str] = None, limit: int = 20):
	"""Print recent interactions with behavior and measurements in a simple table-like text output."""
	init_db()
	conn = get_connection()
	cur = conn.cursor()
	if learner_id:
		cur.execute(
			"""
			SELECT i.id, i.created_at, i.reward, i.behavior_json, i.measurements_json,
			       e.exercise_id, e.title, e.domain, e.difficulty
			FROM interactions i
			LEFT JOIN exercises e ON i.exercise_id = e.exercise_id
			WHERE i.learner_id = ?
			ORDER BY i.id DESC
			LIMIT ?
			""",
			(learner_id, int(limit)),
		)
	else:
		cur.execute(
			"""
			SELECT i.id, i.created_at, i.reward, i.behavior_json, i.measurements_json,
			       e.exercise_id, e.title, e.domain, e.difficulty, i.learner_id
			FROM interactions i
			LEFT JOIN exercises e ON i.exercise_id = e.exercise_id
			ORDER BY i.id DESC
			LIMIT ?
			""",
			(int(limit),),
		)
	rows = cur.fetchall()
	conn.close()

	def _fmt(v):
		return "" if v is None else (f"{v:.3f}" if isinstance(v, (int, float)) else str(v))

	print("\nRecent Interactions" + (f" for {learner_id}" if learner_id else "") + ":")
	print("-" * 80)
	for row in rows:
		if learner_id:
			(iid, created_at, reward, beh_json, meas_json, ex_id, title, domain, diff) = row
			lid = learner_id
		else:
			(iid, created_at, reward, beh_json, meas_json, ex_id, title, domain, diff, lid) = row
		try:
			beh = json.loads(beh_json) if beh_json else {}
		except Exception:
			beh = {}
		try:
			meas = json.loads(meas_json) if meas_json else {}
		except Exception:
			meas = {}
		print(f"ID {iid} | {created_at} | Learner={lid} | {domain} d{diff} | {title}")
		print(f"  Reward={_fmt(reward)} | Acc={_fmt(beh.get('accuracy'))} | WPM={_fmt(beh.get('reading_speed_wpm'))} | Lat={_fmt(beh.get('latency_seconds'))}")
		common_keys = ['elapsed_seconds', 'hints_used', 'words_found', 'expected_segments', 'user_segments']
		present = {k: meas.get(k) for k in common_keys if k in meas}
		if present:
			pairs = ", ".join([f"{k}={_fmt(v)}" for k, v in present.items()])
			print(f"  Measurements: {pairs}")
		print("-")
	print("-" * 80)
