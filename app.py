import os
import sys
import traceback
import time
import glob
import random
from threading import Event, Thread

# Make sure top-level repo path is on import path so speakerid package resolves correctly
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import tensorflow as tf

try:
    import librosa
except ImportError as exc:
    raise ImportError('Please install librosa (`pip install librosa`)') from exc

from speakerid.config import (
    DATA_ROOT,
    LIBRISPEECH_SUBSETS,
    SAMPLE_RATE,
    WINDOW_LENGTH,
    COSINE_MIN_CONFIDENCE,
    UNKNOWN_LABEL,
    OUTPUT_MODELS_DIR,
)
from speakerid.demo import is_voice, normalize_embedding, cohort_normalize_scores, smooth_prediction
from speakerid.mfcc_extraction import extract_mfcc_from_waveform

try:
    from PySide6.QtWidgets import (
        QApplication,
        QMainWindow,
        QPushButton,
        QLabel,
        QTextEdit,
        QLineEdit,
        QVBoxLayout,
        QHBoxLayout,
        QWidget,
        QFileDialog,
    )
    from PySide6.QtGui import QTextCursor
except ImportError:
    from PySide2.QtWidgets import (
        QApplication,
        QMainWindow,
        QPushButton,
        QLabel,
        QTextEdit,
        QLineEdit,
        QVBoxLayout,
        QHBoxLayout,
        QWidget,
        QFileDialog,
    )
    from PySide2.QtGui import QTextCursor

try:
    import pyaudio
except ImportError:
    pyaudio = None

try:
    import soundfile as sf
except ImportError:
    sf = None


class PySideSpeakerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('PySide Speaker ID Trainer')
        self.setGeometry(80, 80, 900, 600)

        self.embed_model = None
        self.tflite_interpreter = None
        self.use_tflite = False

        self.profile_embeddings = {}  # name -> normalized vector
        self.mic_sample = None
        self.selected_profile_speakers = []
        self.conversation_audio = None
        self.conversation_sr = None
        self.conversation_ground_truth = []

        self.live_thread = None
        self.live_flag = Event()
        self.conversation_thread = None
        self.conversation_flag = Event()

        self._init_ui()
        self.auto_load_model()

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        layout = QVBoxLayout()

        button_layout1 = QHBoxLayout()
        self.btn_select_model = QPushButton('Select Keras/TFLite Model')
        self.btn_load_profile_wav = QPushButton('Load 20s Profile WAV')
        self.btn_record_profile_mic = QPushButton('Record 20s Profile (mic)')
        button_layout1.addWidget(self.btn_select_model)
        button_layout1.addWidget(self.btn_load_profile_wav)
        button_layout1.addWidget(self.btn_record_profile_mic)

        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText('Profile name')

        button_layout2 = QHBoxLayout()
        self.btn_start_live = QPushButton('Start Live Cosine Feedback')
        self.btn_stop_live = QPushButton('Stop Live Feedback')
        button_layout2.addWidget(self.name_input)
        button_layout2.addWidget(self.btn_start_live)
        button_layout2.addWidget(self.btn_stop_live)

        button_layout3 = QHBoxLayout()
        self.btn_load_conversation_wav = QPushButton('Load Conversation WAV')
        self.btn_run_conversation_test = QPushButton('Run Conversation Test')
        button_layout3.addWidget(self.btn_load_conversation_wav)
        button_layout3.addWidget(self.btn_run_conversation_test)

        button_layout4 = QHBoxLayout()
        self.speaker_a_input = QLineEdit()
        self.speaker_a_input.setVisible(False)
        self.speaker_b_input = QLineEdit()
        self.speaker_b_input.setVisible(False)
        self.btn_generate_profiles = QPushButton('Generate Random Profiles from LibriSpeech')
        self.btn_generate_convo = QPushButton('Generate Random Conversation from LibriSpeech')
        button_layout4.addWidget(self.btn_generate_profiles)
        button_layout4.addWidget(self.btn_generate_convo)

        self.status_label = QLabel('Status: idle')
        self.log_area = QTextEdit()
        self.log_area.setReadOnly(True)

        layout.addLayout(button_layout1)
        layout.addLayout(button_layout2)
        layout.addLayout(button_layout3)
        layout.addLayout(button_layout4)
        layout.addWidget(self.status_label)
        layout.addWidget(self.log_area)

        central.setLayout(layout)

        self.btn_select_model.clicked.connect(self.on_select_model)
        self.btn_load_profile_wav.clicked.connect(self.on_load_profile_wav)
        self.btn_record_profile_mic.clicked.connect(self.on_record_profile_mic)
        self.btn_load_conversation_wav.clicked.connect(self.on_load_conversation_wav)
        self.btn_run_conversation_test.clicked.connect(self.on_run_conversation_test)
        self.btn_generate_profiles.clicked.connect(self.on_generate_librispeech_profiles)
        self.btn_generate_convo.clicked.connect(self.on_generate_librispeech_conversation)
        self.btn_start_live.clicked.connect(self.on_start_live_feedback)
        self.btn_stop_live.clicked.connect(self.on_stop_live_feedback)

        self._set_profile_buttons_enabled(False)

    def log(self, msg: str, newest_on_top: bool = False):
        self.status_label.setText('Status: ' + msg)
        if newest_on_top:
            existing = self.log_area.toPlainText()
            if existing:
                self.log_area.setPlainText(msg + '\n' + existing)
            else:
                self.log_area.setPlainText(msg)
            self.log_area.moveCursor(QTextCursor.Start)
        else:
            self.log_area.append(msg)
            self.log_area.moveCursor(QTextCursor.End)

    def auto_load_model(self):
        candidates = [
            os.path.join(OUTPUT_MODELS_DIR, 'speaker_id_embedding_model.tflite'),
            os.path.join(OUTPUT_MODELS_DIR, 'speaker_id_embedding_model.keras'),
            os.path.join(OUTPUT_MODELS_DIR, 'speaker_id_embedding_model.h5'),
        ]

        for candidate in candidates:
            if os.path.exists(candidate):
                self.log(f'Found model automatically: {candidate}')
                try:
                    if candidate.endswith('.tflite'):
                        self.tflite_interpreter = tf.lite.Interpreter(model_path=candidate)
                        self.tflite_interpreter.allocate_tensors()
                        self.use_tflite = True
                        self.embed_model = None
                        self.log(f'Loaded TFLite model from {candidate}')
                    else:
                        self.embed_model = tf.keras.models.load_model(candidate)
                        self.use_tflite = False
                        self.tflite_interpreter = None
                        self.log(f'Loaded Keras model from {candidate}')
                    self._set_profile_buttons_enabled(True)
                    return
                except Exception as exc:
                    self.log('Auto model load failed: ' + str(exc))
                    traceback.print_exc()

        self.log('No model found in output/models. Please select manually.')
        self._set_profile_buttons_enabled(False)

    def _set_profile_buttons_enabled(self, enabled: bool):
        self.btn_load_profile_wav.setEnabled(enabled)
        self.btn_record_profile_mic.setEnabled(enabled)
        self.btn_start_live.setEnabled(enabled)
        self.btn_load_conversation_wav.setEnabled(enabled)
        self.btn_run_conversation_test.setEnabled(enabled)

    def on_select_model(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Select model file', '', 'TensorFlow Lite (*.tflite);;Keras H5 (*.h5 *.keras);;All files (*.*)')
        if not path:
            return

        try:
            if path.endswith('.tflite'):
                self.tflite_interpreter = tf.lite.Interpreter(model_path=path)
                self.tflite_interpreter.allocate_tensors()
                self.use_tflite = True
                self.embed_model = None
                self.log(f'Loaded TFLite model from {path}')
            else:
                self.embed_model = tf.keras.models.load_model(path)
                self.use_tflite = False
                self.tflite_interpreter = None
                self.log(f'Loaded Keras model from {path}')
            self._set_profile_buttons_enabled(True)
        except Exception as exc:
            self.log('Model load failed: ' + str(exc))
            traceback.print_exc()


    def _profile_from_audio(self, y: np.ndarray):
        if self.embed_model is None and self.tflite_interpreter is None:
            raise RuntimeError('No model loaded to build profile.')

        if len(y) < 20 * WINDOW_LENGTH:
            raise ValueError('Profile must be 20 seconds (at least)')

        segments = []
        for i in range(20):
            start = i * WINDOW_LENGTH
            end = start + WINDOW_LENGTH
            segment = y[start:end]
            if len(segment) < WINDOW_LENGTH:
                segment = np.pad(segment, (0, WINDOW_LENGTH - len(segment)))
            if not is_voice(segment):
                continue

            emb = self._embed_from_waveform(segment.astype('float32'))
            if emb is not None:
                emb = normalize_embedding(emb)
                segments.append(emb)

        if not segments:
            raise RuntimeError('No valid segment embeddings could be extracted from profile audio.')

        profile_vec = np.mean(np.stack(segments, axis=0), axis=0)
        profile_vec = normalize_embedding(profile_vec)
        return profile_vec, np.stack(segments, axis=0)

    def on_load_profile_wav(self):
        if sf is None:
            self.log('soundfile not installed. pip install soundfile')
            return

        profile_name = self.name_input.text().strip()
        if not profile_name:
            self.log('Please enter a profile name before loading.')
            return

        path, _ = QFileDialog.getOpenFileName(self, 'Choose 20s WAV profile', '', 'WAV files (*.wav);;All files (*.*)')
        if not path:
            return

        try:
            y, sr = sf.read(path, dtype='float32')
            y = np.asarray(y).flatten()
            if sr != SAMPLE_RATE:
                self.log(f'WAV sr={sr}, expected {SAMPLE_RATE}. Resample externally first for best accuracy.')
            if len(y) < 20 * WINDOW_LENGTH:
                self.log(f'Loaded wav is too short ({len(y)/SAMPLE_RATE:.1f}s), needs 20s.')
                return

            profile_embedding, _ = self._profile_from_audio(
                y[:20*WINDOW_LENGTH]
            )
            self.profile_embeddings[profile_name] = profile_embedding
            self.log(f"Loaded profile '{profile_name}' from WAV")
        except Exception as exc:
            self.log('Profile load failed: ' + str(exc))
            traceback.print_exc()

    def on_record_profile_mic(self):
        if pyaudio is None:
            self.log('PyAudio not installed. pip install pyaudio')
            return

        profile_name = self.name_input.text().strip()
        if not profile_name:
            self.log('Please enter a profile name before recording.')
            return

        self.log('Recording 20 seconds of profile from microphone...')
        try:
            pa = pyaudio.PyAudio()
            stream = pa.open(format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE, input=True, frames_per_buffer=WINDOW_LENGTH)
            data = []
            for i in range(20):
                remaining = 20 - i
                self.status_label.setText(f'Recording profile: {remaining}s remaining')
                QApplication.processEvents()
                chunk = stream.read(WINDOW_LENGTH, exception_on_overflow=False)
                data.append(chunk)
            stream.stop_stream()
            stream.close()
            pa.terminate()

            y = np.frombuffer(b''.join(data), dtype=np.int16).astype('float32') / 32768.0
            profile_embedding, _ = self._profile_from_audio(y)
            self.profile_embeddings[profile_name] = profile_embedding
            self.log(f"Recorded profile '{profile_name}' from mic and built embedding")
        except Exception as exc:
            self.log('Profile recording failed: ' + str(exc))
            traceback.print_exc()

    def on_record_mic(self):
        if pyaudio is None:
            self.log('PyAudio not installed. install with pip install pyaudio')
            return

        self.log('Recording 1 second from microphone...')
        try:
            pa = pyaudio.PyAudio()
            stream = pa.open(format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE, input=True, frames_per_buffer=WINDOW_LENGTH)
            data = stream.read(WINDOW_LENGTH, exception_on_overflow=False)
            stream.stop_stream()
            stream.close()
            pa.terminate()

            y = np.frombuffer(data, dtype=np.int16).astype('float32') / 32768.0
            if len(y) < WINDOW_LENGTH:
                y = np.pad(y, (0, WINDOW_LENGTH - len(y)))
            else:
                y = y[:WINDOW_LENGTH]

            self.mic_sample = y
            self.log('Mic sample captured (1s)')
        except Exception as exc:
            self.log('Mic capture failed: ' + str(exc))
            traceback.print_exc()

    def _live_loop(self):
        if pyaudio is None:
            self.log('PyAudio not installed for live feedback.')
            return

        if not self.profile_embeddings:
            self.log('No profiles available; load or record profiles first.')
            stream.close()
            pa.terminate()
            return

        pa = pyaudio.PyAudio()
        stream = pa.open(format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE, input=True, frames_per_buffer=WINDOW_LENGTH)
        self.log('Live cosine feedback started')

        while self.live_flag.is_set():
            try:
                data = stream.read(WINDOW_LENGTH, exception_on_overflow=False)
                y = np.frombuffer(data, dtype=np.int16).astype('float32') / 32768.0

                if not is_voice(y):
                    self.log('[LIVE] silence/noise segment detected, skipping match')
                    time.sleep(0.01)
                    continue

                emb = self._embed_from_waveform(y)
                emb = normalize_embedding(emb)

                scores = [float(np.dot(emb, profile_emb) / (np.linalg.norm(emb) * np.linalg.norm(profile_emb) + 1e-12)) for profile_emb in self.profile_embeddings.values()]
                if scores:
                    norm_scores = cohort_normalize_scores(scores)
                    best_idx = int(np.argmax(norm_scores))
                    best_name = list(self.profile_embeddings.keys())[best_idx]
                    best_score = float(scores[best_idx])
                else:
                    best_name = UNKNOWN_LABEL
                    best_score = 0.0

                prediction = best_name if best_score >= COSINE_MIN_CONFIDENCE else UNKNOWN_LABEL
                status = '✅' if best_score >= COSINE_MIN_CONFIDENCE else '❌'
                top = sorted(zip(self.profile_embeddings.keys(), scores), key=lambda x: x[1], reverse=True)[:3]
                self.log(f"[LIVE] {prediction} {best_score:.3f} {status} | top3: {', '.join([f'{n}:{s:.3f}' for n,s in top])}")

                time.sleep(0.01)
            except Exception as e:
                self.log('Live loop error: ' + str(e))
                break

        stream.stop_stream()
        stream.close()
        pa.terminate()
        self.log('Live feedback stopped')

    def on_start_live_feedback(self):
        if not self.profile_embeddings:
            self.log('No profiles recorded. Please record or load at least one profile first.')
            return

        if not self.embed_model and not self.tflite_interpreter:
            self.log('No model loaded. Please select a model first.')
            return

        if self.live_flag.is_set():
            self.log('Live feedback already running.')
            return

        self.live_flag.set()
        self.live_thread = Thread(target=self._live_loop, daemon=True)
        self.live_thread.start()

    def on_stop_live_feedback(self):
        if self.live_flag.is_set():
            self.live_flag.clear()
            if self.live_thread:
                self.live_thread.join(timeout=2)
            self.log('Stopping live feedback.')
        else:
            self.log('Live feedback not running.')

    def _play_audio_segment(self, y: np.ndarray):
        if pyaudio is None:
            return

        pa = pyaudio.PyAudio()
        stream = pa.open(format=pyaudio.paFloat32, channels=1, rate=SAMPLE_RATE, output=True)
        try:
            stream.write(y.astype('float32').tobytes())
        finally:
            stream.stop_stream()
            stream.close()
            pa.terminate()

    def _conversation_loop(self):
        if self.conversation_audio is None or len(self.profile_embeddings) == 0:
            self.log('Conversation audio or profiles missing.')
            return

        y = self.conversation_audio
        num_segments = len(y) // WINDOW_LENGTH
        if num_segments == 0:
            self.log('Conversation too short for windowed testing.')
            return

        self.log(f'Conversation test starting ({num_segments} segments).')

        last_predictions = []
        last_scores = []

        for i in range(num_segments):
            if not self.conversation_flag.is_set():
                break

            segment = y[i * WINDOW_LENGTH : (i + 1) * WINDOW_LENGTH]
            if len(segment) < WINDOW_LENGTH:
                segment = np.pad(segment, (0, WINDOW_LENGTH - len(segment)))

            scores = []
            if not is_voice(segment):
                predicted = UNKNOWN_LABEL
                best_score = 0.0
            else:
                emb = self._embed_from_waveform(segment.astype('float32'))
                emb = normalize_embedding(emb)

                scores = [float(np.dot(emb, profile_emb) / (np.linalg.norm(emb) * np.linalg.norm(profile_emb) + 1e-12)) for profile_emb in self.profile_embeddings.values()]
                norm_scores = cohort_normalize_scores(scores)
                best_idx = int(np.argmax(norm_scores))
                top_name = list(self.profile_embeddings.keys())[best_idx]
                best_score = float(scores[best_idx])
                predicted = top_name if best_score >= COSINE_MIN_CONFIDENCE else UNKNOWN_LABEL

            last_predictions.append(predicted)
            last_scores.append(best_score)
            if len(last_predictions) > 4:
                last_predictions.pop(0)
                last_scores.pop(0)

            smoothed_predicted = smooth_prediction(last_predictions, last_scores, COSINE_MIN_CONFIDENCE)
            final_predicted = smoothed_predicted

            actual = self.conversation_ground_truth[i] if i < len(self.conversation_ground_truth) else None
            if actual is None:
                correct = (final_predicted == UNKNOWN_LABEL)
            elif actual in self.profile_embeddings:
                correct = (final_predicted == actual)
            else:
                correct = (final_predicted == UNKNOWN_LABEL)

            top_scores = []
            if self.profile_embeddings:
                top_scores = sorted(zip(self.profile_embeddings.keys(), scores), key=lambda x: x[1], reverse=True)[:3]
            self.log(f'[CONVO] seg {i+1}/{num_segments} predicted={final_predicted} actual={actual} correct={correct} score={best_score:.4f} top={top_scores}')

            try:
                self._play_audio_segment(segment)
            except Exception as exc:
                self.log(f'Audio playback failed: {exc}')

            time.sleep(0.05)

        self.log('Conversation test complete.')

    def _collect_librispeech_paths(self, speaker_id):
        paths = []
        for subset in LIBRISPEECH_SUBSETS:
            base = os.path.join(DATA_ROOT, subset, speaker_id)
            if not os.path.isdir(base):
                continue
            paths.extend(glob.glob(os.path.join(base, '**', '*.flac'), recursive=True))
            paths.extend(glob.glob(os.path.join(base, '**', '*.wav'), recursive=True))

        if len(paths) == 0:
            raise RuntimeError(f'Speaker {speaker_id} not found under DATA_ROOT in {LIBRISPEECH_SUBSETS}')

        return sorted(paths)

    def _build_profile_audio(self, speaker_id, secs=20, chunk_secs=2):
        paths = self._collect_librispeech_paths(speaker_id)
        random.shuffle(paths)

        num_chunks = int(np.ceil(secs / chunk_secs))
        collected = []
        for i in range(num_chunks):
            path = paths[i % len(paths)]
            y, sr = librosa.load(path, sr=SAMPLE_RATE)
            target_len = int(chunk_secs * SAMPLE_RATE)
            if len(y) <= target_len:
                y_seg = np.pad(y, (0, target_len - len(y)))
            else:
                start = random.randint(0, len(y) - target_len)
                y_seg = y[start:start + target_len]
            collected.append(y_seg)

        profile = np.concatenate(collected)[: int(secs * SAMPLE_RATE)]
        return profile

    def _get_all_speaker_ids(self):
        speaker_ids = set()
        for subset in LIBRISPEECH_SUBSETS:
            subset_dir = os.path.join(DATA_ROOT, subset)
            if not os.path.isdir(subset_dir):
                continue
            for speaker_dir in os.listdir(subset_dir):
                speaker_path = os.path.join(subset_dir, speaker_dir)
                if os.path.isdir(speaker_path) and speaker_dir.isdigit():
                    speaker_ids.add(speaker_dir)
        return sorted(speaker_ids)

    def _build_conversation_audio(self, speaker_a, speaker_b, unknowns=None, duration=120, turn_sec=2):
        assert duration % turn_sec == 0
        turns = int(duration / turn_sec)

        if unknowns is None:
            all_speaker_ids = self._get_all_speaker_ids()
            unknown_candidates = [s for s in all_speaker_ids if s not in {speaker_a, speaker_b}]
            if len(unknown_candidates) < 3:
                raise RuntimeError('Not enough unique LibriSpeech speakers available for unknown voice candidates.')
            unknowns = random.sample(unknown_candidates, 3)

        mix_speakers = [speaker_a, speaker_b] + unknowns
        self.log(f'Building synthetic conversation with speakers {mix_speakers} ({duration}s, {turn_sec}s turns)')

        audio_pieces = []
        ground_truth = []

        segment_seconds = WINDOW_LENGTH / SAMPLE_RATE
        segments_per_turn = max(1, int(round(turn_sec / segment_seconds)))

        for i in range(turns):
            speaker = random.choice(mix_speakers)
            sample = self._build_profile_audio(speaker, secs=turn_sec, chunk_secs=turn_sec)
            audio_pieces.append(sample)

            for _ in range(segments_per_turn):
                ground_truth.append(speaker)

        convo = np.concatenate(audio_pieces)
        return convo, ground_truth

    def on_generate_librispeech_profiles(self):
        all_speaker_ids = self._get_all_speaker_ids()
        if len(all_speaker_ids) < 2:
            self.log('Not enough speakers in LibriSpeech data to create profiles.')
            return

        speaker_a, speaker_b = random.sample(all_speaker_ids, 2)
        self.selected_profile_speakers = [speaker_a, speaker_b]

        self.status_label.setText(f'Generating profiles for A={speaker_a}, B={speaker_b}')
        self.log(f'Profiles selected: A={speaker_a}, B={speaker_b}')

        try:
            prof_a = self._build_profile_audio(speaker_a)
            prof_b = self._build_profile_audio(speaker_b)

            emb_a, segments_a = self._profile_from_audio(prof_a)
            emb_b, segments_b = self._profile_from_audio(prof_b)

            self.profile_embeddings[speaker_a] = emb_a
            self.profile_embeddings[speaker_b] = emb_b

            out_dir = os.path.join('output', 'conversation')
            os.makedirs(out_dir, exist_ok=True)
            sf.write(os.path.join(out_dir, f'{speaker_a}_profile.wav'), prof_a, SAMPLE_RATE)
            sf.write(os.path.join(out_dir, f'{speaker_b}_profile.wav'), prof_b, SAMPLE_RATE)

            self.log(f'Generated profiles from LibriSpeech for {speaker_a}, {speaker_b} and stored in memory and {out_dir}')
        except Exception as exc:
            self.log('Profile generation failed: ' + str(exc))
            traceback.print_exc()

    def on_generate_librispeech_conversation(self):
        all_speaker_ids = self._get_all_speaker_ids()
        if len(all_speaker_ids) < 5:
            self.log('Not enough speakers in LibriSpeech data for mixed 5-speaker conversation.')
            return

        if len(self.selected_profile_speakers) == 2:
            speaker_a, speaker_b = self.selected_profile_speakers
        else:
            speaker_a, speaker_b = random.sample(all_speaker_ids, 2)
            self.selected_profile_speakers = [speaker_a, speaker_b]

        unknown_candidates = [s for s in all_speaker_ids if s not in {speaker_a, speaker_b}]
        unknowns = random.sample(unknown_candidates, 3)

        self.status_label.setText(f'Conversation speakers: A={speaker_a}, B={speaker_b}, unknowns={unknowns}')
        self.log(f'Randomly selected speaker IDs for conversation: A={speaker_a}, B={speaker_b}, unknowns={unknowns}.')

        convo, gt = self._build_conversation_audio(speaker_a, speaker_b, unknowns=unknowns)
        self.conversation_audio = convo
        self.conversation_sr = SAMPLE_RATE
        self.conversation_ground_truth = gt

        out_dir = os.path.join('output', 'conversation')
        os.makedirs(out_dir, exist_ok=True)
        convo_path = os.path.join(out_dir, f'{speaker_a}_{speaker_b}_convo.wav')
        sf.write(convo_path, convo, SAMPLE_RATE)
        gt_path = os.path.join(out_dir, f'{speaker_a}_{speaker_b}_convo_gt.csv')
        with open(gt_path, 'w') as f:
            f.write('start,end,speaker\n')
            for s, e, sp in gt:
                f.write(f'{s},{e},{sp}\n')

        self.log(f'Generated conversation audio at {convo_path}. GT: {gt_path}')

    def on_load_conversation_wav(self):
        if sf is None:
            self.log('soundfile not installed. pip install soundfile')
            return

        path, _ = QFileDialog.getOpenFileName(self, 'Choose conversation WAV', '', 'WAV files (*.wav);;All files (*.*)')
        if not path:
            return

        try:
            y, sr = sf.read(path, dtype='float32')
            if y.ndim > 1:
                y = np.mean(y, axis=1)
            if sr != SAMPLE_RATE:
                self.log(f'WAV sr={sr}, expected {SAMPLE_RATE}. Resample externally first for best accuracy.')
            self.conversation_audio = np.asarray(y).flatten()
            self.conversation_sr = sr
            self.conversation_ground_truth = []
            self.log(f'Loaded conversation audio ({len(self.conversation_audio)/SAMPLE_RATE:.1f}s)')
        except Exception as exc:
            self.log('Conversation load failed: ' + str(exc))
            traceback.print_exc()

    def on_run_conversation_test(self):
        if self.conversation_audio is None:
            self.log('No conversation loaded. Load a conversation WAV first.')
            return

        if not self.profile_embeddings:
            self.log('No profiles available. Create/load profiles first.')
            return

        if not self.embed_model and not self.tflite_interpreter:
            self.log('No model loaded. Select model first.')
            return

        if self.conversation_flag.is_set():
            self.log('Conversation test already running.')
            return

        self.conversation_flag.set()
        self.conversation_thread = Thread(target=self._conversation_loop, daemon=True)
        self.conversation_thread.start()

    def on_stop_conversation_test(self):
        if self.conversation_flag.is_set():
            self.conversation_flag.clear()
            if self.conversation_thread:
                self.conversation_thread.join(timeout=2)
            self.log('Stopping conversation test.')
        else:
            self.log('Conversation test not running.')


    def _embed_from_waveform(self, waveform):
        # Always use MFCC preprocessing path for the model input.
        mfcc = extract_mfcc_from_waveform(np.array(waveform, dtype='float32'))

        # model expects [batch, time, mfcc, channel]
        if mfcc.ndim == 3:  # (100,40,1)
            mfcc_input = np.expand_dims(mfcc, axis=0)
        elif mfcc.ndim == 2:  # (100,40)
            mfcc_input = np.expand_dims(np.expand_dims(mfcc, -1), 0)
        else:
            raise ValueError(f'Unexpected mfcc rank {mfcc.ndim}')

        if self.use_tflite and self.tflite_interpreter is not None:
            input_details = self.tflite_interpreter.get_input_details()[0]
            output_details = self.tflite_interpreter.get_output_details()[0]

            # verify shape compatibility
            expected_shape = tuple(input_details['shape'])
            if mfcc_input.shape != expected_shape:
                # allow replacing batch dim only
                if expected_shape[0] == 1 and mfcc_input.shape[1:] == expected_shape[1:]:
                    pass
                else:
                    raise ValueError(f'MFCC shape {mfcc_input.shape} incompatible with model input {expected_shape}')

            self.tflite_interpreter.set_tensor(input_details['index'], mfcc_input.astype(np.float32))
            self.tflite_interpreter.invoke()
            emb = self.tflite_interpreter.get_tensor(output_details['index'])[0]
            # External L2 normalization ensures TFLite output is safe and matches the rest of the inference pipeline.
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb = emb / norm
            return emb

        if self.embed_model is not None:
            # keras model also expects MFCC input in this branch
            emb_out = self.embed_model.predict(mfcc_input, verbose=0)
            try:
                from speakerid.model import extract_model_embedding
            except ImportError:
                raise
            emb = extract_model_embedding(emb_out)
            if emb.ndim > 1:
                emb = emb[0]
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb = emb / norm
            return emb

        raise RuntimeError('No embedding model is loaded')

    def on_test_profile(self):
        if self.mic_sample is None:
            self.log('No sample available. Record mic or load WAV first.')
            self.log('No profiles available. Build profiles first.')
            return

        try:
            emb = self._embed_from_waveform(self.mic_sample.astype('float32'))
            scores = [(k, float(np.dot(emb, v) / (np.linalg.norm(emb) * np.linalg.norm(v) + 1e-12))) for k, v in self.profile_embeddings.items()]
            scores.sort(key=lambda x: x[1], reverse=True)

            if not scores:
                self.log('No profiles to compare')
                return

            self.log('--- match results ---')
            for i, (speaker, sc) in enumerate(scores[:6], start=1):
                flag = '✅' if sc >= COSINE_MIN_CONFIDENCE else '❌'
                self.log(f'{i}: {speaker} {sc:.4f} {flag}')

            best, bscore = scores[0]
            predicted = best if bscore >= COSINE_MIN_CONFIDENCE else UNKNOWN_LABEL
            self.log(f'Predicted >= threshold: {predicted} ({bscore:.4f})')
        except Exception as exc:
            self.log('Profile match failed: ' + str(exc))
            traceback.print_exc()


def main():
    app = QApplication(sys.argv)
    win = PySideSpeakerApp()
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
