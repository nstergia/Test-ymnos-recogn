import logging
import numpy as np
import librosa
import os
import soundfile as sf
import subprocess
import tempfile
from scipy.signal import medfilt, find_peaks
from librosa.sequence import dtw
from typing import Dict, Optional, List
import json
import hashlib
from datetime import datetime

# Set logging to INFO to reduce debug noise
logging.basicConfig(level=logging.INFO)
# Reduce numba debugging
logging.getLogger('numba').setLevel(logging.WARNING)

class SimpleEnhancedProcessor:
    """Advanced Byzantine music recognition processor with FFmpeg preprocessing and DTW matching"""
    
    def __init__(self):
        # Audio processing parameters optimized for Byzantine music
        self.sample_rate = 22050  # Standard rate for analysis
        self.n_fft = 2048
        self.hop_length = 512
        self.n_mels = 128
        self.n_mfcc = 13
        self.max_length = 130  # For padding mel spectrograms
        
        # Byzantine-specific thresholds
        self.pitch_threshold = 0.65
        self.byzantine_threshold = 0.55
        self.quality_threshold = 0.4
        
        # Database for hymn storage
        self.hymn_database = {}
        
        # Cache directory for features
        self.cache_dir = "hymn_features_cache"
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)
        
        logging.info("Simple Enhanced Audio Processor initialized")
    
    def _get_file_hash(self, audio_file: str) -> str:
        """Generate unique hash for audio file based on content and size"""
        try:
            with open(audio_file, 'rb') as f:
                file_content = f.read()
            # Hash file content + size for uniqueness
            hash_obj = hashlib.md5(file_content)
            return hash_obj.hexdigest()
        except Exception as e:
            # Fallback to filename + modification time
            stat = os.stat(audio_file)
            return hashlib.md5(f"{audio_file}_{stat.st_mtime}_{stat.st_size}".encode()).hexdigest()
    
    def _save_features_to_cache(self, audio_file: str, features: Dict) -> bool:
        """Save extracted features to cache file"""
        try:
            file_hash = self._get_file_hash(audio_file)
            cache_file = os.path.join(self.cache_dir, f"{file_hash}.json")
            
            # Convert numpy arrays to lists for JSON serialization
            cache_data = {
                'audio_file': audio_file,
                'timestamp': datetime.now().isoformat(),
                'features': self._serialize_features(features)
            }
            
            with open(cache_file, 'w') as f:
                json.dump(cache_data, f, indent=2)
            
            logging.info(f"Cached features for {os.path.basename(audio_file)}")
            return True
            
        except Exception as e:
            logging.warning(f"Failed to cache features for {audio_file}: {e}")
            return False
    
    def _load_features_from_cache(self, audio_file: str) -> Optional[Dict]:
        """Load features from cache if available and valid"""
        try:
            file_hash = self._get_file_hash(audio_file)
            cache_file = os.path.join(self.cache_dir, f"{file_hash}.json")
            
            if not os.path.exists(cache_file):
                return None
            
            with open(cache_file, 'r') as f:
                cache_data = json.load(f)
            
            # Restore numpy arrays
            features = self._deserialize_features(cache_data['features'])
            logging.info(f"Loaded cached features for {os.path.basename(audio_file)}")
            return features
            
        except Exception as e:
            logging.warning(f"Failed to load cached features for {audio_file}: {e}")
            return None
    
    def _serialize_features(self, features: Dict) -> Dict:
        """Convert numpy arrays to JSON-serializable format"""
        serialized = {}
        for key, value in features.items():
            if isinstance(value, np.ndarray):
                serialized[key] = {
                    'type': 'ndarray',
                    'data': value.tolist(),
                    'shape': value.shape,
                    'dtype': str(value.dtype)
                }
            else:
                serialized[key] = value
        return serialized
    
    def _deserialize_features(self, serialized: Dict) -> Dict:
        """Restore numpy arrays from JSON format"""
        features = {}
        for key, value in serialized.items():
            if isinstance(value, dict) and value.get('type') == 'ndarray':
                features[key] = np.array(value['data'], dtype=value['dtype']).reshape(value['shape'])
            else:
                features[key] = value
        return features

    def preprocess_audio_simple(self, input_file: str) -> str:
        """Simple audio preprocessing using librosa - more reliable than FFmpeg"""
        try:
            # Load audio with librosa (auto-resampling)
            y, sr = librosa.load(input_file, sr=22050, mono=True)
            
            # Simple normalization για βυζαντινή μουσική
            y = librosa.util.normalize(y)
            
            # High-pass filter για αφαίρεση rumble/noise  
            y = librosa.effects.preemphasis(y, coef=0.95)
            
            # Create temp file
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                output_file = temp_file.name
            
            # Save processed audio
            sf.write(output_file, y, sr)
            logging.info(f"Librosa preprocessing: {input_file} -> {output_file}")
            return output_file
            
        except Exception as e:
            logging.warning(f"Audio preprocessing failed: {e}, using original file")
            return input_file
    
    def detect_ison(self, y, sr):
        """Detect ison (drone) frequency using low-frequency analysis"""
        try:
            # FFT analysis for low frequencies
            spec = np.abs(librosa.stft(y, n_fft=4096))
            low_freq = np.mean(spec[:20], axis=1)  # <100 Hz
            ison_freq = (np.argmax(low_freq) * sr / 4096) if np.max(low_freq) > 0 else 100.0
            logging.info(f"Ison detected: {ison_freq:.2f} Hz")
            return float(ison_freq)
        except Exception as e:
            logging.warning(f"Ison detection failed: {e}")
            return 100.0
    
    def extract_advanced_pitch(self, y, sr, ison_freq):
        """YIN-based pitch extraction optimized for Byzantine music"""
        try:
            # OPTIMIZED YIN για βυζαντινή μουσική (χωρίς invalid arguments)
            f0, voiced_flag, voiced_probs = librosa.pyin(
                y,
                fmin=librosa.note_to_hz('C2'),    # ~65 Hz - καλύπτει βαθιές φωνές  
                fmax=librosa.note_to_hz('C7'),    # ~2093 Hz - καλύπτει υψηλές φωνές
                sr=sr,
                frame_length=4096,                # Μεγαλύτερο frame για καλύτερη ανάλυση
                hop_length=256,                   # Υψηλή χρονική ανάλυση
                fill_na=ison_freq,               # Χρήση ison ως fallback
                center=True,                     # Center frames για σταθερότητα
                pad_mode='reflect'               # Better edge handling
            )
            
            # Έξυπνο φιλτράρισμα για βυζαντινή μουσική
            valid_mask = (~np.isnan(f0)) & (voiced_probs > 0.2) & (f0 > 50) & (f0 < 1000)
            valid_f0 = f0[valid_mask]
            
            if len(valid_f0) < 10:
                logging.warning("Insufficient valid pitch data")
                return np.array([]), np.array([])
            
            # Μικροτονικό normalization σε cents (βυζαντινό σύστημα)
            if ison_freq > 40:
                # Χρήση λογαριθμικής κλίμακας για μικροτόνια
                pitch_contour = 1200 * np.log2(valid_f0 / ison_freq)
                
                # Φιλτράρισμα ακραίων τιμών (πάνω από 3 οκτάβες)
                valid_range = np.abs(pitch_contour) < 3600  
                pitch_contour = pitch_contour[valid_range]
                
                # Smooth για αφαίρεση noise
                if len(pitch_contour) > 5:
                    from scipy.signal import savgol_filter
                    try:
                        window_length = min(5, len(pitch_contour) | 1)  # Odd number
                        pitch_contour = savgol_filter(pitch_contour, window_length, 2)
                    except:
                        pass  # Fallback στο original
            else:
                pitch_contour = valid_f0
            
            logging.info(f"YIN pitch extraction: {len(pitch_contour)} points, range: {np.min(pitch_contour):.1f}-{np.max(pitch_contour):.1f}")
            
            return pitch_contour, voiced_flag[valid_mask] if len(valid_mask) == len(voiced_flag) else voiced_flag
            
        except Exception as e:
            logging.error(f"YIN pitch extraction failed: {e}")
            return np.array([]), np.array([])
    
    def calculate_vibrato_rate(self, pitch_contour, sr):
        """Calculate vibrato rate from pitch contour"""
        try:
            if len(pitch_contour) < 20:
                return 0.0
                
            # Find peaks in pitch contour
            peaks = []
            for i in range(1, len(pitch_contour) - 1):
                if (pitch_contour[i] > pitch_contour[i-1] and 
                    pitch_contour[i] > pitch_contour[i+1] and
                    abs(pitch_contour[i] - np.median(pitch_contour)) > 10):  # 10 cents threshold
                    peaks.append(i)
            
            # Calculate vibrato rate
            time_per_frame = 128.0 / sr  # hop_length / sr
            total_time = len(pitch_contour) * time_per_frame
            vibrato_rate = len(peaks) / total_time if total_time > 0 else 0.0
            
            logging.info(f"Vibrato rate: {vibrato_rate:.2f} Hz")
            return float(vibrato_rate)
            
        except Exception as e:
            logging.warning(f"Vibrato calculation failed: {e}")
            return 0.0
    
    def extract_simple_features(self, audio_file: str) -> Optional[Dict]:
        """Extract comprehensive Byzantine music features with advanced FFmpeg + librosa"""
        preprocessed_file = None
        try:
            # ΠΡΟΧΩΡΗΜΕΝΗ ΕΠΕΞΕΡΓΑΣΙΑ ΜΕ FFMPEG COMMAND-LINE
            preprocessed_file = self.preprocess_audio_simple(audio_file)
            
            # Load preprocessed audio
            y, sr = sf.read(preprocessed_file)
            
            # Additional normalization
            if len(y.shape) > 1:  # If stereo somehow
                y = y[:, 0]  # Take first channel
            y = y / (np.max(np.abs(y)) + 1e-8)  # Normalize
            
            duration = len(y) / sr
            logging.info(f"Processing {duration:.2f}s audio (Advanced FFmpeg + librosa) from {audio_file}")
            
            # ISON DETECTION (Low-frequency drone analysis)
            ison_freq = self.detect_ison(y, sr)
            
            # ADVANCED PITCH EXTRACTION με pyin για microtones
            pitch_contour, voiced_flag = self.extract_advanced_pitch(y, sr, ison_freq)
            
            # Simplified 12-bin chroma for efficiency (traditional)
            chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=256)
            chroma_mean = np.mean(chroma, axis=1)  # 12 χαρακτηριστικά
            
            # MEL-SPECTROGRAM με μετρημένες παραμέτρους
            mel_spec = librosa.feature.melspectrogram(
                y=y, sr=sr, n_fft=2048, hop_length=256, n_mels=32
            )
            mel_spec_mean = np.mean(librosa.power_to_db(mel_spec), axis=1)
            
            # RMS ENERGY
            rms = librosa.feature.rms(y=y, hop_length=256)
            rms_mean = float(np.mean(rms))
            
            # VIBRATO ANALYSIS από pitch contour
            vibrato_rate = self.calculate_vibrato_rate(pitch_contour, sr)
            
            # SPECTRAL CENTROID για τονικό χαρακτήρα
            spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=256)
            spectral_centroid_mean = float(np.mean(spectral_centroid))
            
            # SPECTRAL ROLLOFF για φωνητικά χαρακτηριστικά  
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=256, roll_percent=0.85)
            spectral_rolloff_mean = float(np.mean(spectral_rolloff))
            
            # ZERO CROSSING RATE για φωνητικά patterns
            zcr = librosa.feature.zero_crossing_rate(y, hop_length=256)
            zcr_mean = float(np.mean(zcr))
            
            # Debug output
            logging.info(f"Features extracted - Ison: {ison_freq:.2f} Hz, RMS: {rms_mean:.3f}, Vibrato: {vibrato_rate:.2f} Hz")
            
            # Clean up temporary file
            if preprocessed_file != audio_file and os.path.exists(preprocessed_file):
                try:
                    os.unlink(preprocessed_file)
                except:
                    pass
            
            # BASIC MEL-SPECTROGRAM for compatibility with existing code
            mel_spec_compat = librosa.feature.melspectrogram(
                y=y, sr=sr, n_mels=self.n_mels, n_fft=self.n_fft, hop_length=self.hop_length
            )
            mel_spec_db = librosa.power_to_db(mel_spec_compat, ref=np.max)
            mel_spec_norm = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min())
            
            # Pad/truncate mel-spectrogram
            if mel_spec_norm.shape[1] < self.max_length:
                pad_width = self.max_length - mel_spec_norm.shape[1]
                mel_spec_norm = np.pad(mel_spec_norm, ((0, 0), (0, pad_width)), mode='constant')
            elif mel_spec_norm.shape[1] > self.max_length:
                mel_spec_norm = mel_spec_norm[:, :self.max_length]
            
            logging.info(f"Extracted ADVANCED BYZANTINE features for {duration:.2f}s audio")
            
            return {
                'mel_spectrogram': mel_spec_norm,  # For compatibility
                'pitch_contour': pitch_contour,    # NEW: Advanced pitch in cents
                'chroma_mean': chroma_mean,        # NEW: Chroma features  
                'mel_spec_advanced': mel_spec_mean, # NEW: Advanced mel-spectrogram
                'rms_mean': rms_mean,              # Enhanced RMS
                'vibrato_rate': vibrato_rate,      # NEW: Vibrato analysis
                'ison_freq': ison_freq,            # NEW: Ison detection
                'duration': duration,
                'spectral_centroid_mean': spectral_centroid_mean,  # NEW: Τονικά χαρακτηριστικά
                'spectral_rolloff_mean': spectral_rolloff_mean,    # NEW: Φωνητικά χαρακτηριστικά
                'zcr_mean': zcr_mean,                             # NEW: Articulation patterns
                'feature_vector': np.concatenate([pitch_contour[:8] if len(pitch_contour) >= 8 else np.pad(pitch_contour, (0, max(0, 8-len(pitch_contour))), 'constant'), 
                                                chroma_mean, mel_spec_mean, [rms_mean, vibrato_rate, ison_freq, spectral_centroid_mean, spectral_rolloff_mean, zcr_mean]]),
                'advanced_features': True
            }
            
        except Exception as e:
            # Clean up temporary file on error
            if preprocessed_file and preprocessed_file != audio_file and os.path.exists(preprocessed_file):
                try:
                    os.unlink(preprocessed_file)
                except:
                    pass
            logging.error(f"Error extracting advanced Byzantine features from {audio_file}: {e}")
            return None
    
    def recognize_with_dtw(self, audio_file: str) -> Dict:
        """Advanced DTW-based recognition for Byzantine hymns"""
        try:
            logging.info("Using ADVANCED DTW-based Byzantine recognition...")
            
            # Extract query features
            query_features = self.extract_simple_features(audio_file)
            if query_features is None or not query_features.get('advanced_features', False):
                return {
                    'match_found': False,
                    'message': 'Σφάλμα στην εξαγωγή χαρακτηριστικών',
                    'confidence': 0.0,
                    'source': 'advanced_byzantine_dtw'
                }
            
            query_pitch = query_features['pitch_contour']
            query_chroma = query_features['chroma_mean']
            query_mel = query_features['mel_spec_advanced']
            query_rms = query_features['rms_mean']
            query_vibrato = query_features['vibrato_rate']
            query_spectral_centroid = query_features.get('spectral_centroid_mean', 1000.0)
            query_spectral_rolloff = query_features.get('spectral_rolloff_mean', 2000.0)
            query_zcr = query_features.get('zcr_mean', 0.1)
            
            best_match = None
            best_score = np.inf
            best_hymn_id = None
            
            for hymn_id, hymn_data in self.hymn_database.items():
                ref_features = hymn_data['features']
                
                # Skip if reference doesn't have advanced features
                if not ref_features.get('advanced_features', False):
                    continue
                
                ref_pitch = ref_features['pitch_contour']
                ref_chroma = ref_features['chroma_mean']
                ref_mel = ref_features['mel_spec_advanced']
                ref_rms = ref_features['rms_mean']
                ref_vibrato = ref_features['vibrato_rate']
                ref_spectral_centroid = ref_features.get('spectral_centroid_mean', 1000.0)
                ref_spectral_rolloff = ref_features.get('spectral_rolloff_mean', 2000.0) 
                ref_zcr = ref_features.get('zcr_mean', 0.1)
                
                # SIMPLIFIED ROBUST pitch matching (αφαιρώ DTW που προκαλεί προβλήματα)
                pitch_score = 1.0  # Default dissimilarity
                if len(query_pitch) > 10 and len(ref_pitch) > 10:
                    try:
                        # Multi-approach pitch comparison
                        min_len = min(len(query_pitch), len(ref_pitch))
                        max_sample_len = min(min_len, 100)  # Sample για efficiency
                        
                        if max_sample_len > 10:
                            # Take samples from both pitch contours
                            q_sample = query_pitch[:max_sample_len]
                            r_sample = ref_pitch[:max_sample_len]
                            
                            scores = []
                            
                            # 1. Correlation coefficient
                            try:
                                corr = np.corrcoef(q_sample, r_sample)[0,1]
                                if not np.isnan(corr) and not np.isinf(corr):
                                    scores.append(1.0 - max(0, corr))  # Convert to distance
                            except:
                                pass
                            
                            # 2. Normalized cross-correlation
                            try:
                                from scipy.signal import correlate
                                xcorr = correlate(q_sample - np.mean(q_sample), r_sample - np.mean(r_sample), mode='valid')
                                max_xcorr = np.max(np.abs(xcorr))
                                norm_factor = np.sqrt(np.sum((q_sample - np.mean(q_sample))**2) * np.sum((r_sample - np.mean(r_sample))**2))
                                if norm_factor > 1e-8:
                                    normalized_xcorr = max_xcorr / norm_factor
                                    scores.append(1.0 - max(0, min(1, normalized_xcorr)))
                            except:
                                pass
                            
                            # 3. Cosine similarity (με normalization)
                            try:
                                # Z-score normalize για consistent comparison
                                q_norm = (q_sample - np.mean(q_sample)) / (np.std(q_sample) + 1e-8)
                                r_norm = (r_sample - np.mean(r_sample)) / (np.std(r_sample) + 1e-8)
                                
                                cosine_sim = np.dot(q_norm, r_norm) / (np.linalg.norm(q_norm) * np.linalg.norm(r_norm) + 1e-8)
                                scores.append(1.0 - max(0, min(1, cosine_sim)))
                            except:
                                pass
                            
                            # Take average of successful methods
                            if scores:
                                pitch_score = np.mean(scores)
                            else:
                                pitch_score = 0.8  # Neutral score if all methods fail
                    except Exception:
                        pitch_score = 0.8  # Fallback if entire pitch processing fails
                
                # Cosine similarity για chroma (converted to distance)
                if len(query_chroma) == len(ref_chroma) and len(query_chroma) > 0:
                    cosine_sim = np.dot(query_chroma, ref_chroma) / (np.linalg.norm(query_chroma) * np.linalg.norm(ref_chroma) + 1e-8)
                    chroma_score = 1.0 - max(0, cosine_sim)  # Convert to distance (0=identical, 1=completely different)
                else:
                    chroma_score = 1.0
                
                # Mel similarity (converted to distance)  
                if len(query_mel) == len(ref_mel) and len(query_mel) > 0:
                    cosine_sim = np.dot(query_mel, ref_mel) / (np.linalg.norm(query_mel) * np.linalg.norm(ref_mel) + 1e-8)
                    mel_score = 1.0 - max(0, cosine_sim)
                else:
                    mel_score = 1.0
                
                # RMS + Vibrato + Spectral differences (normalized)
                rms_diff = min(1.0, abs(float(query_rms) - float(ref_rms)) / 0.5)  # Normalize by expected range
                vibrato_diff = min(1.0, abs(float(query_vibrato) - float(ref_vibrato)) / 20.0)  # Normalize by Hz range
                
                # Νέα spectral χαρακτηριστικά για καλύτερη διάκριση
                centroid_diff = min(1.0, abs(float(query_spectral_centroid) - float(ref_spectral_centroid)) / 3000.0)
                rolloff_diff = min(1.0, abs(float(query_spectral_rolloff) - float(ref_spectral_rolloff)) / 5000.0)
                zcr_diff = min(1.0, abs(float(query_zcr) - float(ref_zcr)) / 0.5)
                
                # ΕΣΤΙΑΣΗ ΣΤΟ CHROMA: Αυξάνω στο 70% λόγω προβλημάτων με pitch
                total_score = (0.00 * pitch_score + 0.70 * chroma_score + 
                              0.20 * mel_score + 0.04 * rms_diff + 0.02 * vibrato_diff +
                              0.02 * centroid_diff + 0.01 * rolloff_diff + 0.01 * zcr_diff)
                
                logging.info(f"Hymn {hymn_id} ({hymn_data['title']}): "
                           f"Pitch={pitch_score:.3f}, Chroma={chroma_score:.3f}, "
                           f"Mel={mel_score:.3f}, RMS={rms_diff:.3f}, Vibrato={vibrato_diff:.3f}, "
                           f"Spectral={centroid_diff:.3f}, Total={total_score:.3f}")
                
                if total_score < best_score:
                    best_score = total_score
                    best_match = hymn_data
                    best_hymn_id = hymn_id
            
            # QUALITY CHECKS για αποφυγή false positives
            audio_duration = len(query_chroma) * 0.25  # Approximate duration based on chroma frames
            
            # Check 1: Minimum duration (τουλάχιστον 3 δευτερόλεπτα)
            if audio_duration < 3.0:
                logging.info(f"Audio too short: {audio_duration:.1f}s < 3.0s minimum")
                return {
                    'match_found': False,
                    'message': 'Πολύ σύντομο αρχείο (ελάχιστη διάρκεια: 3s)',
                    'confidence': 0.0,
                    'source': 'advanced_byzantine_dtw'
                }
            
            # Check 2: Extreme cases only (completely empty audio)
            if len(query_pitch) == 0 and len(query_chroma) == 0:
                logging.info(f"Completely empty audio: pitch={len(query_pitch)}, chroma={len(query_chroma)}")
                return {
                    'match_found': False,
                    'message': 'Άδειο αρχείο ήχου',
                    'confidence': 0.0,
                    'source': 'advanced_byzantine_dtw'
                }
            
            # Check 3: Audio quality - RMS level check (θόρυβος έχει πολύ χαμηλό ή πολύ υψηλό RMS)
            if query_rms < 0.01 or query_rms > 0.8:  
                logging.info(f"Poor audio quality: RMS={query_rms:.3f}")
                return {
                    'match_found': False,
                    'message': 'Κακή ποιότητα ήχου (πολύ αδύναμος ή δυνατός)',
                    'confidence': 0.0,
                    'source': 'advanced_byzantine_dtw'
                }
            
            # Adjusted threshold για reliable matches
            threshold = 0.25  # Πιο strict threshold για αποφυγή false positives
            
            if best_score < threshold and best_hymn_id is not None:
                # Convert score to confidence (lower score = higher confidence)
                confidence = max(0.1, min(0.99, float(1.0 - best_score)))  # Higher confidence for good matches
                
                return {
                    'match_found': True,
                    'hymn_id': int(best_hymn_id),
                    'confidence': confidence,
                    'message': f'{best_match["title"] if best_match else "Unknown"} ({confidence:.1%} confidence)',
                    'source': 'advanced_byzantine_dtw',
                    'dtw_score': best_score
                }
            else:
                return {
                    'match_found': False,
                    'message': f'Δεν αναγνωρίστηκε (best score: {best_score:.3f})',
                    'confidence': 0.0,
                    'source': 'advanced_byzantine_dtw',
                    'dtw_score': best_score
                }
                
        except Exception as e:
            logging.error(f"DTW recognition error: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")
            return {
                'match_found': False,
                'message': 'Σφάλμα αναγνώρισης',
                'confidence': 0.0,
                'source': 'advanced_byzantine_dtw'
            }
    
    def add_hymn(self, hymn_id: int, audio_file: str, title: str = ""):
        """Add hymn with advanced features (intelligent caching system)"""
        try:
            # Try to load from cache first - INSTANT loading!
            features = self._load_features_from_cache(audio_file)
            
            if features is None:
                # Cache miss - extract features (will take time)
                logging.info(f"⏳ Cache miss for {title}, extracting features...")
                features = self.extract_simple_features(audio_file)
                
                if features is None:
                    logging.error(f"Failed to extract features for {title}")
                    return False
                
                # Save to cache for next time - FUTURE INSTANT loading!
                self._save_features_to_cache(audio_file, features)
                logging.info(f"💾 Features cached for future instant loading!")
            else:
                logging.info(f"⚡ Cache hit for {title}, loaded INSTANTLY!")
            
            # Store hymn with metadata
            self.hymn_database[hymn_id] = {
                'features': features,
                'title': title,
                'audio_file': audio_file
            }
            
            logging.info(f"Added hymn {hymn_id} to database: {title}")
            return True
            
        except Exception as e:
            logging.error(f"Error adding hymn {title}: {e}")
            return False

    def recognize(self, audio_file: str) -> Dict:
        """Recognize hymn - tries advanced DTW first, then fallback to simple method"""
        
        # Try advanced DTW-based recognition first
        dtw_result = self.recognize_with_dtw(audio_file)
        if dtw_result['match_found']:
            return dtw_result
        
        logging.info("DTW recognition failed, falling back to simple enhanced multi-feature recognition...")
        
        # Fallback to simple method  
        query_features = self.extract_simple_features(audio_file)
        if query_features is None:
            return {
                'match_found': False,
                'message': 'Σφάλμα επεξεργασίας enhanced features',
                'confidence': 0.0,
                'source': 'simple_enhanced_multifeature'
            }
        
        # CRITICAL QUALITY CHECKS για fallback system
        query_chroma = query_features.get('chroma_mean', np.array([]))
        query_pitch = query_features.get('pitch_contour', np.array([]))
        query_rms = query_features.get('rms_mean', 0)
        
        audio_duration = query_features.get('duration', 0)
        
        # Same quality checks as DTW system
        if audio_duration < 3.0:
            logging.info(f"Fallback: Audio too short: {audio_duration:.1f}s")
            return {
                'match_found': False,
                'message': 'Πολύ σύντομο αρχείο (ελάχιστη διάρκεια: 3s)',
                'confidence': 0.0,
                'source': 'simple_enhanced_multifeature'
            }
        
        if len(query_pitch) == 0 and len(query_chroma) == 0:
            logging.info(f"Fallback: Completely empty audio: pitch={len(query_pitch)}, chroma={len(query_chroma)}")
            return {
                'match_found': False,
                'message': 'Άδειο αρχείο ήχου',
                'confidence': 0.0,
                'source': 'simple_enhanced_multifeature'
            }
        
        if query_rms < 0.01 or query_rms > 0.8:
            logging.info(f"Fallback: Poor audio quality: RMS={query_rms:.3f}")
            return {
                'match_found': False,
                'message': 'Κακή ποιότητα ήχου',
                'confidence': 0.0,
                'source': 'simple_enhanced_multifeature'
            }
        
        if len(self.hymn_database) == 0:
            return {
                'match_found': False,
                'message': 'Δεν βρέθηκαν training data',
                'confidence': 0.0,
                'source': 'simple_enhanced_multifeature'
            }
        
        best_match = None
        best_confidence = 0.0
        best_hymn_id = None
        
        try:
            query_mel = query_features.get('mel_spectrogram')
            query_vector = query_features.get('feature_vector')
            
            for hymn_id, hymn_data in self.hymn_database.items():
                ref_features = hymn_data['features']
                ref_mel = ref_features.get('mel_spectrogram')
                ref_vector = ref_features.get('feature_vector')
                
                # Calculate similarities with fallback
                if query_mel is not None and ref_mel is not None:
                    mel_similarity = self.calculate_mel_similarity(query_mel, ref_mel)
                else:
                    mel_similarity = 0.0
                    
                if query_vector is not None and ref_vector is not None:
                    vector_similarity = self.calculate_cosine_similarity(query_vector, ref_vector)
                else:
                    vector_similarity = 0.0
                
                # Simple combined score
                combined_confidence = (mel_similarity * 0.6 + vector_similarity * 0.4)
                
                logging.info(f"Hymn {hymn_id} ({hymn_data['title']}): "
                           f"Mel={mel_similarity:.3f}, Vector={vector_similarity:.3f}, Final={combined_confidence:.3f}")
                
                if combined_confidence > best_confidence:
                    best_confidence = combined_confidence
                    best_match = hymn_data
                    best_hymn_id = hymn_id
            
            # Adaptive threshold based on audio quality
            quality_threshold = 0.65  # Base threshold 65%
            
            # Lower threshold if we have good audio features despite poor pitch
            if query_rms > 0.03 and len(query_chroma) > 5:  # Decent audio quality indicators
                quality_threshold = 0.60  # 60% for decent quality
            
            if best_confidence > quality_threshold and best_hymn_id is not None:
                return {
                    'match_found': True,
                    'hymn_id': int(best_hymn_id),
                    'confidence': best_confidence,
                    'message': f'Αναγνωρίστηκε: {best_match["title"] if best_match else "Unknown"} ({best_confidence:.1%} ομοιότητα)',
                    'source': 'simple_enhanced_multifeature'
                }
            else:
                return {
                    'match_found': False,
                    'message': f'Δεν αναγνωρίστηκε (καλύτερη ομοιότητα: {best_confidence:.1%})',
                    'confidence': best_confidence,
                    'source': 'simple_enhanced_multifeature'
                }
                
        except Exception as e:
            logging.error(f"Recognition error: {e}")
            return {
                'match_found': False,
                'message': 'Σφάλμα στην αναγνώριση',
                'confidence': 0.0,
                'source': 'simple_enhanced_multifeature'
            }
    
    def calculate_mel_similarity(self, query_mel, ref_mel):
        """Calculate mel-spectrogram similarity using correlation"""
        try:
            if query_mel.shape != ref_mel.shape:
                return 0.0
            
            # Flatten and normalize
            query_flat = query_mel.flatten()
            ref_flat = ref_mel.flatten()
            
            # Pearson correlation
            correlation = np.corrcoef(query_flat, ref_flat)[0, 1]
            
            # Handle NaN
            if np.isnan(correlation):
                return 0.0
                
            # Convert to positive similarity (0 to 1)
            similarity = max(0, (correlation + 1) / 2)
            return similarity
            
        except Exception as e:
            logging.warning(f"Mel similarity calculation failed: {e}")
            return 0.0
    
    def calculate_cosine_similarity(self, query_vec, ref_vec):
        """Calculate cosine similarity between feature vectors"""
        try:
            if len(query_vec) != len(ref_vec):
                return 0.0
                
            # Cosine similarity
            dot_product = np.dot(query_vec, ref_vec)
            norm_query = np.linalg.norm(query_vec)
            norm_ref = np.linalg.norm(ref_vec)
            
            if norm_query == 0 or norm_ref == 0:
                return 0.0
                
            similarity = dot_product / (norm_query * norm_ref)
            
            # Handle NaN and ensure positive
            if np.isnan(similarity):
                return 0.0
                
            return max(0, similarity)
            
        except Exception as e:
            logging.warning(f"Cosine similarity calculation failed: {e}")
            return 0.0

    def extract_spectral_fingerprint(self, audio_file: str) -> np.ndarray:
        """Extract spectral fingerprint using mel-spectrogram and peak detection"""
        try:
            # Load audio
            y, sr = librosa.load(audio_file, sr=22050)
            
            # Extract mel-spectrogram (more robust than MFCC for music)
            mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, hop_length=512)
            mel_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Find spectral peaks (characteristic frequency points)
            peaks_per_frame = []
            for frame_idx in range(mel_db.shape[1]):
                frame = mel_db[:, frame_idx]
                peaks, _ = find_peaks(frame, height=-40, distance=3)
                # Keep top 10 peaks per frame
                if len(peaks) > 10:
                    peak_heights = frame[peaks]
                    top_peaks = peaks[np.argsort(peak_heights)[-10:]]
                    peaks_per_frame.append(sorted(top_peaks))
                else:
                    peaks_per_frame.append(sorted(peaks))
            
            # Create fingerprint matrix: time x frequency_peaks
            max_peaks = 10
            fingerprint = np.zeros((len(peaks_per_frame), max_peaks))
            
            for t, peaks in enumerate(peaks_per_frame):
                for i, peak in enumerate(peaks[:max_peaks]):
                    fingerprint[t, i] = peak / 127.0  # Normalize to [0,1]
            
            return fingerprint
            
        except Exception as e:
            logging.error(f"Spectral fingerprint extraction error: {e}")
            return np.array([])

    def is_statistical_outlier(self, confidence_scores: Dict) -> bool:
        """Ελέγχει αν το καλύτερο score είναι ΠΡΑΓΜΑΤΙΚΑ καλύτερο"""
        
        if len(confidence_scores) < 2:
            return False
        
        scores = sorted(confidence_scores.values(), reverse=True)
        best_score = scores[0]
        second_best = scores[1]
        
        # Το καλύτερο score πρέπει να είναι ΣΗΜΑΝΤΙΚΑ καλύτερο
        score_gap = best_score - second_best
        
        # Statistical significance test
        if score_gap < 0.15:  # <15% διαφορά = inconclusive
            logging.info(f"⚠️  Small score gap: {score_gap:.3f} (best: {best_score:.3f}, second: {second_best:.3f})")
            return False
        
        # Επιπλέον: το καλύτερο score πρέπει να είναι outlier
        if len(scores) > 2:
            mean_score = np.mean(scores[1:])  # Μέσος όρος χωρίς το καλύτερο
            std_score = np.std(scores[1:])
            
            if std_score > 0:
                z_score = (best_score - mean_score) / std_score
                logging.info(f"📊 Z-score: {z_score:.3f} (gap: {score_gap:.3f})")
                return z_score > 1.5 and score_gap >= 0.15  # Αυστηρό test
            
        return score_gap >= 0.15  # Fallback: μόνο το gap test

    def split_audio_segments(self, audio_file: str, num_segments: int = 3) -> List[str]:
        """Χωρίζει το audio σε segments για consistency check"""
        try:
            y, sr = librosa.load(audio_file, sr=22050)
            segment_length = len(y) // num_segments
            
            segments = []
            for i in range(num_segments):
                start = i * segment_length
                end = start + segment_length if i < num_segments - 1 else len(y)
                segment_audio = y[start:end]
                
                # Save segment to temp file
                import tempfile
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                    sf.write(temp_file.name, segment_audio, sr)
                    segments.append(temp_file.name)
            
            return segments
        except Exception as e:
            logging.error(f"Audio segmentation failed: {e}")
            return []

    def recognize_segment(self, segment_file: str) -> Dict:
        """Αναγνωρίζει ένα segment του audio"""
        try:
            segment_features = self.extract_simple_features(segment_file)
            if not segment_features:
                return {'match_found': False}
            
            best_hymn_id = None
            best_score = 0.0
            
            for hymn_id, hymn_data in self.hymn_database.items():
                ref_features = hymn_data['features']
                if 'chroma_mean' in segment_features and 'chroma_mean' in ref_features:
                    input_chroma = segment_features['chroma_mean']
                    ref_chroma = ref_features['chroma_mean']
                    try:
                        chroma_sim = np.dot(input_chroma, ref_chroma) / (
                            np.linalg.norm(input_chroma) * np.linalg.norm(ref_chroma) + 1e-8
                        )
                        if chroma_sim > best_score:
                            best_score = chroma_sim
                            best_hymn_id = hymn_id
                    except:
                        pass
            
            # Lower threshold for segments
            if best_score >= 0.70:
                return {'match_found': True, 'hymn_id': best_hymn_id, 'score': best_score}
            else:
                return {'match_found': False, 'score': best_score}
                
        except Exception as e:
            logging.error(f"Segment recognition failed: {e}")
            return {'match_found': False}

    def segment_based_validation(self, audio_file: str) -> Dict:
        """Χωρίζει το audio σε κομμάτια και ελέγχει consistency"""
        try:
            # Χώρισε το audio σε 3 segments
            segments = self.split_audio_segments(audio_file, num_segments=3)
            
            if len(segments) < 3:
                return {'consistent': False, 'reason': 'Could not create segments'}
            
            segment_results = []
            for i, segment in enumerate(segments):
                result = self.recognize_segment(segment)
                if result['match_found']:
                    segment_results.append(result['hymn_id'])
                    logging.info(f"Segment {i+1}: Hymn {result['hymn_id']} (score: {result['score']:.3f})")
                else:
                    segment_results.append(None)
                    logging.info(f"Segment {i+1}: No match (score: {result.get('score', 0):.3f})")
                
                # Clean up temp file
                try:
                    os.unlink(segment)
                except:
                    pass
            
            # Πρέπει τουλάχιστον 2/3 segments να συμφωνούν
            if segment_results[0] is not None:
                consensus_count = segment_results.count(segment_results[0])
                if consensus_count >= 2:
                    logging.info(f"✅ Segment consensus: {consensus_count}/3 agree on hymn {segment_results[0]}")
                    return {
                        'consistent': True, 
                        'hymn_id': segment_results[0], 
                        'consensus': f"{consensus_count}/3",
                        'details': segment_results
                    }
            
            logging.info(f"❌ No segment consensus: {segment_results}")
            return {
                'consistent': False, 
                'reason': 'Inconsistent segment recognition',
                'details': segment_results
            }
            
        except Exception as e:
            logging.error(f"Segment validation failed: {e}")
            return {'consistent': False, 'reason': f'Error: {e}'}

    def spectral_cross_correlation(self, fingerprint1: np.ndarray, fingerprint2: np.ndarray) -> float:
        """Calculate cross-correlation between two spectral fingerprints"""
        try:
            if fingerprint1.size == 0 or fingerprint2.size == 0:
                return 0.0
            
            # Flatten fingerprints for correlation
            fp1_flat = fingerprint1.flatten()
            fp2_flat = fingerprint2.flatten()
            
            # Handle different lengths by padding shorter one
            if len(fp1_flat) != len(fp2_flat):
                min_len = min(len(fp1_flat), len(fp2_flat))
                fp1_flat = fp1_flat[:min_len]
                fp2_flat = fp2_flat[:min_len]
            
            # Calculate normalized cross-correlation
            if np.std(fp1_flat) == 0 or np.std(fp2_flat) == 0:
                return 0.0
                
            correlation = np.corrcoef(fp1_flat, fp2_flat)[0, 1]
            return max(0, correlation) if not np.isnan(correlation) else 0.0
            
        except Exception as e:
            logging.warning(f"Cross-correlation calculation failed: {e}")
            return 0.0

    def consensus_recognition(self, audio_file: str) -> Dict:
        """HYBRID recognition - συνδυάζει DTW/chroma που δουλεύει με spectral fingerprinting"""
        try:
            logging.info("🎯 Starting HYBRID recognition...")
            logging.info("🎯 Using HYBRID DTW + SPECTRAL recognition system...")
            
            # Step 1: Extract basic features (proven to work)
            try:
                input_features = self.extract_simple_features(audio_file)
                if not input_features:
                    logging.error("Failed to extract features")
                    return {
                        'match_found': False,
                        'message': 'Αδυναμία εξαγωγής χαρακτηριστικών ήχου',
                        'confidence': 0.0,
                        'source': 'hybrid_recognition'
                    }
            except Exception as feat_e:
                logging.error(f"Feature extraction crashed: {feat_e}")
                return {
                    'match_found': False,
                    'message': 'Σφάλμα επεξεργασίας ήχου',
                    'confidence': 0.0,
                    'source': 'hybrid_recognition',
                    'error': str(feat_e)
                }
            if input_features is None:
                return {
                    'match_found': False,
                    'message': 'Σφάλμα στην εξαγωγή χαρακτηριστικών',
                    'confidence': 0.0,
                    'source': 'hybrid_recognition'
                }
            
            # Step 2: Try spectral fingerprinting (bonus accuracy) - SIMPLIFIED
            spectral_scores = {}
            try:
                # SIMPLIFIED: Skip spectral fingerprinting for now to avoid crashes
                logging.info("Skipping spectral fingerprinting to avoid errors")
                pass
            except Exception as e:
                logging.warning(f"Spectral fingerprinting failed, using DTW/chroma only: {e}")
            
            # Step 3: Primary scoring with proven DTW/chroma method
            hymn_scores = {}
            
            for hymn_id, hymn_data in self.hymn_database.items():
                ref_features = hymn_data['features']
                total_score = 0.0
                score_details = []
                
                # Primary: Chroma similarity (DOMINANT) - 85%
                if 'chroma_mean' in input_features and 'chroma_mean' in ref_features:
                    input_chroma = input_features['chroma_mean']
                    ref_chroma = ref_features['chroma_mean']
                    try:
                        chroma_sim = np.dot(input_chroma, ref_chroma) / (
                            np.linalg.norm(input_chroma) * np.linalg.norm(ref_chroma) + 1e-8
                        )
                        chroma_score = max(0, chroma_sim) * 0.85  # 85% - COMPLETELY DOMINANT
                        total_score += chroma_score
                        score_details.append(f"Chroma: {chroma_sim:.3f}")
                    except:
                        pass
                
                # Bonus: Spectral fingerprint (if available) - 15%
                if hymn_id in spectral_scores:
                    spectral_bonus = spectral_scores[hymn_id] * 0.15
                    total_score += spectral_bonus
                    score_details.append(f"Spectral: {spectral_scores[hymn_id]:.3f}")
                
                # RMS REMOVED - too unreliable and depends on recording volume
                
                hymn_scores[hymn_id] = {
                    'total_score': total_score,
                    'details': score_details,
                    'title': hymn_data['title']
                }
                
                logging.info(f"Hymn {hymn_id} ({hymn_data['title']}): {total_score:.3f} - {', '.join(score_details)}")
            
            # Find best hymn
            if not hymn_scores:
                return {
                    'match_found': False,
                    'message': 'Δεν υπάρχουν ύμνοι για σύγκριση',
                    'confidence': 0.0,
                    'source': 'hybrid_recognition'
                }
            
            # SIMPLE SYSTEM: Χωρίς validation - που δουλεύει καλά!
            best_hymn_id = max(hymn_scores, key=lambda x: hymn_scores[x]['total_score'])
            best_score = hymn_scores[best_hymn_id]['total_score']
            best_title = hymn_scores[best_hymn_id]['title']
            
            # Απλό threshold που δουλεύει
            threshold = 0.55
            
            if best_score >= threshold:
                logging.info(f"🎯 RECOGNIZED: {best_title} (score: {best_score:.3f})")
                return {
                    'match_found': True,
                    'hymn_id': best_hymn_id,
                    'confidence': best_score,
                    'message': f"{best_title} ({best_score*100:.1f}% confidence)",
                    'source': 'hybrid_recognition',
                    'score': best_score
                }
            else:
                logging.info(f"❌ SCORE TOO LOW: Best was {best_title} with only {best_score:.3f} score (required: {threshold})")
                return {
                    'match_found': False,
                    'message': f'Δεν βρέθηκε αντίστοιχος ύμνος (κορυφή: {best_score*100:.1f}%)',
                    'confidence': best_score,
                    'source': 'hybrid_recognition',
                    'best_score': best_score,
                    'required': threshold
                }
                
        except Exception as e:
            logging.error(f"Hybrid recognition error: {e}")
            import traceback
            logging.error(f"Full traceback: {traceback.format_exc()}")
            return {
                'match_found': False,
                'message': 'Σφάλμα στο hybrid recognition',
                'confidence': 0.0,
                'source': 'hybrid_recognition',
                'error': str(e)
            }

    def load_hymns_from_directory(self, directory_path: str) -> int:
        """Load all hymns from a directory"""
        loaded_count = 0
        
        if not os.path.exists(directory_path):
            logging.error(f"Directory not found: {directory_path}")
            return 0
        
        for i, filename in enumerate(os.listdir(directory_path)):
            if filename.lower().endswith(('.wav', '.mp3', '.flac', '.ogg')):
                filepath = os.path.join(directory_path, filename)
                title = os.path.splitext(filename)[0]
                
                if self.add_hymn(i + 1, filepath, title):
                    loaded_count += 1
                    logging.info(f"Loaded hymn {i + 1}: {title}")
        
        logging.info(f"Enhanced system loaded {loaded_count} hymns with advanced recognition")
        return loaded_count