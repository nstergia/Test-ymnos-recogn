import os
import logging
import librosa
import soundfile as sf
import acoustid
import json
import base64
import numpy as np
import whisper
import tempfile
from typing import List, Tuple, Optional, Dict, Any
from sklearn.metrics.pairwise import cosine_similarity
from difflib import SequenceMatcher

try:
    import audioread
    AUDIOREAD_AVAILABLE = True
except ImportError:
    AUDIOREAD_AVAILABLE = False

class AudioProcessor:
    """Handles audio processing and recognition using Chromaprint/pyacoustid"""
    
    def __init__(self):
        """Initialize audio processor with chromaprint and whisper"""
        self.fingerprints_db = {}  # In-memory storage for fingerprints
        self.fingerprint_length = 120  # Default fingerprint duration in seconds
        
        # Initialize Whisper for speech recognition (optional, for better recognition)
        self.whisper_available = False
        try:
            logging.info("Attempting to initialize Whisper speech recognition...")
            self.whisper_model = whisper.load_model("tiny")  # Tiny model for fast recognition
            self.whisper_available = True
            logging.info("Whisper speech recognition initialized successfully")
        except Exception as e:
            logging.warning(f"Whisper initialization failed (optional feature): {str(e)}")
            logging.info("Continuing without speech recognition - audio+librosa still available")
            self.whisper_available = False
            self.whisper_model = None
        
        try:
            # Test if chromaprint is available
            test_fingerprint = acoustid.fingerprint_file
            self.chromaprint_available = True
            logging.info("Chromaprint audio fingerprinting initialized successfully")
            # Load existing fingerprints from database
            self._load_fingerprints_from_db()
        except Exception as e:
            logging.error(f"Failed to initialize Chromaprint: {str(e)}")
            self.chromaprint_available = False
            logging.warning("Audio fingerprinting will be disabled")
    
    def normalize_audio_format(self, filepath):
        """Convert audio to standard format for Dejavu"""
        try:
            # Load audio file
            y, sr = librosa.load(filepath, sr=22050, mono=True)
            
            # Create normalized filename
            base_name = os.path.splitext(filepath)[0]
            normalized_path = f"{base_name}_normalized.wav"
            
            # Save as WAV
            sf.write(normalized_path, y, sr)
            
            return normalized_path
        except Exception as e:
            logging.error(f"Audio normalization failed: {str(e)}")
            return filepath
    
    def fingerprint_audio(self, filepath: str, song_name: str) -> Optional[str]:
        """Generate hybrid audio fingerprint using Chromaprint + Librosa features"""
        if not self.chromaprint_available:
            logging.warning(f"Chromaprint not available, skipping fingerprinting for: {song_name}")
            return None
        
        try:
            # Generate Chromaprint fingerprint
            duration, chromaprint_fp = acoustid.fingerprint_file(filepath)
            
            if chromaprint_fp is None:
                logging.error(f"Failed to generate Chromaprint fingerprint for: {song_name}")
                return None
            
            # Generate Librosa features for Byzantine music analysis
            librosa_features = self._extract_librosa_features(filepath)
            
            if librosa_features is None:
                logging.warning(f"Failed to extract librosa features for: {song_name}, using Chromaprint only")
                librosa_features = {}
            
            # Store both fingerprints in memory and encode for database storage
            chromaprint_b64 = base64.b64encode(chromaprint_fp).decode('utf-8')
            
            self.fingerprints_db[song_name] = {
                'fingerprint': chromaprint_fp,  # Chromaprint bytes
                'fingerprint_b64': chromaprint_b64,  # For database storage
                'librosa_features': librosa_features,  # Librosa features dict
                'duration': duration,
                'filepath': filepath
            }
            
            logging.info(f"Successfully fingerprinted: {song_name} (duration: {duration:.2f}s)")
            return chromaprint_b64
            
        except Exception as e:
            logging.error(f"Fingerprinting failed for {song_name}: {str(e)}")
            return None
    
    def _extract_librosa_features(self, filepath: str) -> Optional[Dict[str, Any]]:
        """Extract advanced audio features using Librosa for Byzantine music analysis"""
        try:
            # Load audio with librosa
            y, sr = librosa.load(filepath, sr=22050, mono=True)
            
            if len(y) == 0:
                return None
            
            # Extract various features specialized for Byzantine music
            features = {}
            
            # 1. MFCC (Mel-frequency cepstral coefficients) - captures timbre
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            features['mfcc_mean'] = np.mean(mfcc, axis=1).tolist()
            features['mfcc_var'] = np.var(mfcc, axis=1).tolist()
            
            # 2. Chroma features - captures harmonic content (important for Byzantine modes)
            try:
                chroma = librosa.feature.chroma_stft(y=y, sr=sr)
                features['chroma_mean'] = np.mean(chroma, axis=1).tolist()
                features['chroma_var'] = np.var(chroma, axis=1).tolist()
            except AttributeError:
                # Fallback if chroma_stft not available
                logging.warning("Chroma features not available, skipping")
                features['chroma_mean'] = [0.0] * 12
                features['chroma_var'] = [0.0] * 12
            
            # 3. Spectral features - captures voice characteristics
            spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
            features['spectral_centroid_mean'] = float(np.mean(spectral_centroid))
            features['spectral_centroid_var'] = float(np.var(spectral_centroid))
            
            # 4. Zero crossing rate - captures speech/voice patterns
            zcr = librosa.feature.zero_crossing_rate(y)
            features['zcr_mean'] = float(np.mean(zcr))
            features['zcr_var'] = float(np.var(zcr))
            
            # 5. RMS Energy - captures volume dynamics
            rms = librosa.feature.rms(y=y)
            features['rms_mean'] = float(np.mean(rms))
            features['rms_var'] = float(np.var(rms))
            
            # 6. Tonnetz - harmonic network features (good for Byzantine modes)
            try:
                # Generate chroma first for tonnetz
                chroma_for_tonnetz = librosa.feature.chroma_stft(y=y, sr=sr)
                tonnetz = librosa.feature.tonnetz(y=y, sr=sr, chroma=chroma_for_tonnetz)
                features['tonnetz_mean'] = np.mean(tonnetz, axis=1).tolist()
                features['tonnetz_var'] = np.var(tonnetz, axis=1).tolist()
            except Exception as e:
                logging.warning(f"Tonnetz features failed: {str(e)}, using fallback")
                features['tonnetz_mean'] = [0.0] * 6
                features['tonnetz_var'] = [0.0] * 6
            
            logging.info(f"Successfully extracted {len(features)} librosa feature groups")
            return features
            
        except Exception as e:
            logging.error(f"Librosa feature extraction failed: {str(e)}")
            return None
    
    def recognize_audio(self, filepath: str) -> dict:
        """Recognize audio file using hybrid Chromaprint + Librosa fingerprinting"""
        if not self.chromaprint_available:
            return {
                'match_found': False,
                'message': 'Η υπηρεσία αναγνώρισης δεν είναι ακόμα διαθέσιμη. Παρακαλώ καταχωρήστε ύμνους πρώτα.'
            }
        
        if not self.fingerprints_db:
            return {
                'match_found': False,
                'message': 'Δεν υπάρχουν καταχωρημένοι ύμνοι για αναγνώριση. Παρακαλώ καταχωρήστε ύμνους πρώτα.'
            }
        
        logging.info(f"Starting hybrid recognition for: {filepath}")
        logging.info(f"Available fingerprints: {list(self.fingerprints_db.keys())}")
        
        try:
            # Generate Chromaprint fingerprint for the query audio
            query_duration, query_fingerprint = acoustid.fingerprint_file(filepath)
            
            logging.info(f"Query audio duration: {query_duration:.2f}s")
            logging.info(f"Query fingerprint length: {len(query_fingerprint) if query_fingerprint else 0} bytes")
            
            # Generate Librosa features for the query audio
            query_features = self._extract_librosa_features(filepath)
            
            if query_features:
                logging.info(f"Successfully extracted librosa features for query")
            else:
                logging.warning("Failed to extract librosa features, using Chromaprint only")
            
            # SECRET: Extract speech/lyrics from query audio for text matching
            query_text = self._extract_speech_from_audio(filepath)
            if query_text:
                logging.info(f"Speech recognition successful: {len(query_text)} characters")
            else:
                logging.warning("No speech detected or speech recognition failed")
            
            # Find best match using TRIPLE HYBRID comparison: Audio + Librosa + Text
            if query_fingerprint:
                best_match = self._find_best_match(query_fingerprint, query_duration, query_features, query_text)
                logging.info(f"Best match result: {best_match}")
            else:
                best_match = None
                logging.warning("No query fingerprint generated")
            
            if best_match:
                song_name, confidence = best_match
                
                # Extract metadata from song name
                title_parts = song_name.split(' – ')
                hymn_data = {
                    'title': title_parts[0],
                    'details': ' – '.join(title_parts[1:]) if len(title_parts) > 1 else ''
                }
                
                return {
                    'match_found': True,
                    'hymn': hymn_data,
                    'confidence': confidence,
                    'message': f"Βρέθηκε: {song_name}"
                }
            else:
                return {
                    'match_found': False,
                    'message': 'Δεν βρέθηκε αντίστοιχος ύμνος στη βάση δεδομένων'
                }
                
        except Exception as e:
            logging.error(f"Recognition failed: {str(e)}")
            return {
                'match_found': False,
                'error': f'Σφάλμα αναγνώρισης: {str(e)}'
            }
    
    def _find_best_match(self, query_fingerprint: bytes, query_duration: float, query_features: Optional[Dict] = None, query_text: str = "") -> Optional[Tuple[str, float]]:
        """Find the best matching fingerprint using Librosa-first approach for Byzantine music"""
        best_score = 0
        best_match = None
        
        # For Byzantine music, prioritize hybrid analysis
        if query_features and query_text:
            threshold = 0.35  # Balanced threshold for triple hybrid mode
            logging.info(f"Using TRIPLE HYBRID mode: Audio + Librosa + Text")
        elif query_features:
            threshold = 0.45  # Higher threshold for better specificity in librosa-only mode
            logging.info(f"Using ENHANCED LIBROSA-ONLY mode for Byzantine music analysis")
        else:
            threshold = 0.30
            logging.info(f"Using Chromaprint fallback mode")
            if not query_fingerprint:
                return None
        
        logging.info(f"Comparing query against {len(self.fingerprints_db)} stored fingerprints")
        
        scores = []  # Store all scores for analysis
        
        for song_name, data in self.fingerprints_db.items():
            stored_fingerprint = data['fingerprint']
            stored_duration = data['duration']
            stored_features = data.get('librosa_features', {})
            
            # Get stored lyrics from database for text comparison
            stored_lyrics = ""
            try:
                from models import Hymn
                hymn = Hymn.query.filter_by(title=song_name).first()
                if hymn and hymn.lyrics:
                    stored_lyrics = hymn.lyrics
            except Exception as e:
                logging.warning(f"Could not fetch lyrics for {song_name}: {str(e)}")
            
            if not stored_fingerprint:
                logging.warning(f"No fingerprint data for: {song_name}")
                continue
            
            # 1. Chromaprint similarity
            chromaprint_similarity = self._calculate_fingerprint_similarity(query_fingerprint, stored_fingerprint)
            
            # 2. Librosa features similarity (if available)
            librosa_similarity = 0.0
            if query_features and stored_features:
                librosa_similarity = self._calculate_librosa_similarity(query_features, stored_features)
            
            # 3. Duration similarity with penalty for very short stored hymns
            duration_diff = abs(query_duration - stored_duration) / max(query_duration, stored_duration)
            duration_factor = max(0, 1 - duration_diff)
            
            # Strong penalty for very short stored hymns that get false high duration scores
            if stored_duration < 15 and query_duration > stored_duration * 1.5:
                duration_factor *= 0.3  # Heavy penalty for short hymns with long queries
            
            # 4. Calculate text similarity if available
            text_similarity = 0.0
            if query_text and stored_lyrics:
                text_similarity = self._calculate_text_similarity(query_text, stored_lyrics)
                logging.info(f"  - Text similarity: {text_similarity:.3f}")
            elif query_text:
                logging.info(f"  - Text similarity: N/A (no stored lyrics)")
            
            # 5. Score calculation optimized for Byzantine music with TEXT BOOST
            if query_features and stored_features and query_text and stored_lyrics:
                # TRIPLE HYBRID MODE: Audio + Librosa + Text (BEST for Byzantine music!)
                librosa_similarity = self._calculate_librosa_similarity(query_features, stored_features)
                logging.info(f"  - Librosa similarity: {librosa_similarity:.3f}")
                
                # Smart weighting for Byzantine hymns:
                # 50% librosa (musical), 30% text (lyrics), 20% duration/audio
                audio_score = librosa_similarity * 0.50
                text_score = text_similarity * 0.30
                duration_score = duration_factor * 0.20
                
                score = audio_score + text_score + duration_score
                
                # MASSIVE bonus for good text match (lyrics are key for Byzantine hymns!)
                if text_similarity > 0.8:
                    score *= 1.15  # 15% bonus for excellent text match
                elif text_similarity > 0.6:
                    score *= 1.10  # 10% bonus for good text match
                elif text_similarity > 0.4:
                    score *= 1.05  # 5% bonus for decent text match
                
                logging.info(f"  - TRIPLE HYBRID SCORE: {score:.3f} (audio: {audio_score:.3f}, text: {text_score:.3f}, duration: {duration_score:.3f})")
                
            elif query_features and stored_features:
                # LIBROSA-ONLY MODE: For when no text available
                librosa_similarity = self._calculate_librosa_similarity(query_features, stored_features)
                logging.info(f"  - Librosa similarity: {librosa_similarity:.3f}")
                
                if librosa_similarity > 0:
                    # Use primarily librosa features for Byzantine music with anti-short-hymn bias
                    if stored_duration < 15:  # Short stored hymns get less duration weight
                        score = librosa_similarity * 0.95 + duration_factor * 0.05
                    elif query_duration < 15:
                        score = librosa_similarity * 0.88 + duration_factor * 0.12
                    else:
                        score = librosa_similarity * 0.82 + duration_factor * 0.18
                    
                    # Bonus for excellent librosa match
                    if librosa_similarity > 0.8:
                        score *= 1.08  # 8% bonus for excellent match
                    elif librosa_similarity > 0.7:
                        score *= 1.04  # 4% bonus for good match
                    
                    logging.info(f"  - LIBROSA SCORE: {score:.3f}")
                else:
                    # Fallback to chromaprint if librosa fails
                    if query_duration < 15:
                        score = chromaprint_similarity * 0.95 + duration_factor * 0.05
                    else:
                        score = chromaprint_similarity * 0.85 + duration_factor * 0.15
                    logging.info(f"  - CHROMAPRINT FALLBACK: {score:.3f}")
            else:
                # Chromaprint only mode (fallback)
                if query_duration < 15:
                    score = chromaprint_similarity * 0.95 + duration_factor * 0.05
                else:
                    score = chromaprint_similarity * 0.85 + duration_factor * 0.15
                logging.info(f"  - CHROMAPRINT ONLY: {score:.3f}")
            
            # Penalty for very short recordings
            if query_duration < 5:
                score *= 0.8
            
            scores.append((song_name, chromaprint_similarity, librosa_similarity, duration_factor, score))
            
            logging.info(f"Song: {song_name}")
            logging.info(f"  - Chromaprint similarity: {chromaprint_similarity:.3f}")
            logging.info(f"  - Duration factor: {duration_factor:.3f}")
            logging.info(f"  - Combined score: {score:.3f}")
            
            if score > best_score:
                best_score = score
                if score > threshold:
                    best_match = (song_name, score)
                    logging.info(f"  - NEW BEST MATCH!")
        
        # Enhanced confidence check with hybrid analysis
        if best_match and len(scores) > 1:
            sorted_scores = sorted(scores, key=lambda x: x[4], reverse=True)  # Sort by combined score
            best_combined = sorted_scores[0][4]
            second_best_combined = sorted_scores[1][4] if len(sorted_scores) > 1 else 0
            
            # Calculate gap in combined score
            score_gap = best_combined - second_best_combined
            logging.info(f"Combined score gap between best and second: {score_gap:.3f}")
            
            # Confidence analysis for librosa-first approach
            if query_features:
                # Librosa mode: More strict for better accuracy
                min_gap = 0.06   # 6% gap required for better discrimination
                min_score = 0.55  # Slightly higher minimum score
            else:
                # Chromaprint fallback - be more conservative
                min_gap = 0.04
                min_score = 0.70
            
            # Multi-level confidence checks
            if best_score > 0.85:
                logging.info("EXCELLENT confidence - accepting match")
            elif best_score > 0.75:
                logging.info("HIGH confidence - accepting match")
            elif best_score > 0.65 and score_gap > 0.05:  # Increased gap requirement
                logging.info("GOOD confidence with sufficient gap - accepting match")
            elif score_gap < min_gap and best_score < min_score:
                logging.warning(f"LOW confidence - gap: {score_gap:.3f} < {min_gap:.3f}, score: {best_score:.3f} < {min_score:.3f}")
                best_match = None
        
        logging.info(f"Final best match: {best_match} with score: {best_score:.3f}")
        return best_match
    
    def _calculate_fingerprint_similarity(self, fp1: bytes, fp2: bytes) -> float:
        """Calculate similarity between two Chromaprint fingerprints using bit-wise comparison"""
        if not fp1 or not fp2:
            return 0.0
            
        # Exact match
        if fp1 == fp2:
            return 1.0
            
        try:
            # Convert to integers for bit-wise operations
            # Chromaprint fingerprints are compressed bit arrays
            len1, len2 = len(fp1), len(fp2)
            if len1 == 0 or len2 == 0:
                return 0.0
            
            # Take the minimum length for comparison
            min_len = min(len1, len2)
            
            # Calculate Hamming distance (number of different bits)
            hamming_distance = 0
            total_bits = 0
            
            # Compare byte by byte using XOR
            for i in range(min_len):
                byte_diff = fp1[i] ^ fp2[i]  # XOR to find different bits
                # Count number of 1s in the result (different bits)
                hamming_distance += bin(byte_diff).count('1')
                total_bits += 8  # 8 bits per byte
            
            if total_bits == 0:
                return 0.0
                
            # Calculate similarity as 1 - (hamming_distance / total_bits)
            similarity = 1.0 - (hamming_distance / total_bits)
            
            # For Chromaprint, even 70-80% similarity can indicate a match
            # Apply more conservative boosting for Byzantine music
            if similarity > 0.75:
                similarity = min(1.0, similarity * 1.1)  # Small boost for very good matches
            elif similarity > 0.65:
                similarity = min(1.0, similarity * 1.05)  # Minimal boost for good matches
            
            return max(0.0, similarity)
            
        except Exception as e:
            logging.error(f"Error calculating fingerprint similarity: {str(e)}")
            # Fallback to simple byte comparison
            min_len = min(len(fp1), len(fp2))
            if min_len == 0:
                return 0.0
            matches = sum(1 for i, j in zip(fp1[:min_len], fp2[:min_len]) if i == j)
            return matches / min_len
    
    def _calculate_librosa_similarity(self, features1: Dict[str, Any], features2: Dict[str, Any]) -> float:
        """Calculate similarity between librosa features using cosine similarity"""
        try:
            if not features1 or not features2:
                return 0.0
            
            # Extract all comparable features
            similarities = []
            
            # Compare feature vectors that should exist in both
            feature_keys = ['mfcc_mean', 'mfcc_var', 'chroma_mean', 'chroma_var', 
                          'tonnetz_mean', 'tonnetz_var']
            
            for key in feature_keys:
                if key in features1 and key in features2:
                    vec1 = np.array(features1[key]).reshape(1, -1)
                    vec2 = np.array(features2[key]).reshape(1, -1)
                    
                    if vec1.size > 0 and vec2.size > 0 and vec1.shape == vec2.shape:
                        sim = cosine_similarity(vec1, vec2)[0][0]
                        similarities.append(sim)
            
            # Compare scalar features
            scalar_keys = ['spectral_centroid_mean', 'spectral_centroid_var', 
                          'zcr_mean', 'zcr_var', 'rms_mean', 'rms_var']
            
            scalar_diffs = []
            for key in scalar_keys:
                if key in features1 and key in features2:
                    val1, val2 = features1[key], features2[key]
                    if val1 != 0 or val2 != 0:
                        # Normalized absolute difference
                        diff = abs(val1 - val2) / (max(abs(val1), abs(val2)) + 1e-8)
                        scalar_diffs.append(1 - diff)  # Convert to similarity
            
            # Combine similarities
            all_similarities = similarities + scalar_diffs
            
            if not all_similarities:
                return 0.0
            
            # Enhanced weighting for Byzantine music characteristics
            if len(similarities) >= 4:  # We have enough vector features
                vector_sim = np.mean(similarities)
                scalar_sim = np.mean(scalar_diffs) if scalar_diffs else 0.4
                
                # Special emphasis on chroma and tonnetz for Byzantine modes
                if len(similarities) >= 6:  # We have all features including chroma and tonnetz
                    # Extract individual feature similarities for special weighting
                    mfcc_sim = np.mean(similarities[0:2]) if len(similarities) > 1 else similarities[0]
                    chroma_sim = np.mean(similarities[2:4]) if len(similarities) > 3 else 0.5
                    tonnetz_sim = np.mean(similarities[4:6]) if len(similarities) > 5 else 0.5
                    
                    # 40% chroma, 35% MFCC, 25% tonnetz for Byzantine music
                    vector_sim = chroma_sim * 0.4 + mfcc_sim * 0.35 + tonnetz_sim * 0.25
                
                # 80% weight on vector features, 20% on scalar for Byzantine music
                combined = vector_sim * 0.8 + scalar_sim * 0.2
            else:
                combined = np.mean(all_similarities)
            
            return max(0.0, min(1.0, float(combined)))
            
        except Exception as e:
            logging.error(f"Error calculating librosa similarity: {str(e)}")
            return 0.0
    
    def _load_fingerprints_from_db(self):
        """Load existing fingerprints from database into memory"""
        try:
            # Import here to avoid circular imports
            from models import Hymn
            
            hymns = Hymn.query.filter(Hymn.fingerprinted == True, Hymn.fingerprint_data.isnot(None)).all()
            
            for hymn in hymns:
                if hymn.fingerprint_data:
                    try:
                        # Decode base64 fingerprint back to bytes
                        fingerprint = base64.b64decode(hymn.fingerprint_data.encode('utf-8'))
                        
                        # Extract librosa features for stored hymns if file exists
                        librosa_features = {}
                        if hymn.file_path and os.path.exists(hymn.file_path):
                            librosa_features = self._extract_librosa_features(hymn.file_path)
                            if librosa_features:
                                logging.info(f"Extracted librosa features for stored hymn: {hymn.title}")
                            else:
                                logging.warning(f"Failed to extract librosa features for: {hymn.title}")
                        
                        self.fingerprints_db[hymn.title] = {
                            'fingerprint': fingerprint,
                            'fingerprint_b64': hymn.fingerprint_data,
                            'librosa_features': librosa_features,  # Include librosa features
                            'duration': hymn.duration or 0,
                            'filepath': hymn.file_path,
                            'hymn_id': hymn.id
                        }
                        
                        logging.info(f"Loaded fingerprint for: {hymn.title}")
                        
                    except Exception as e:
                        logging.error(f"Failed to load fingerprint for {hymn.title}: {str(e)}")
                        
            logging.info(f"Loaded {len(self.fingerprints_db)} fingerprints from database")
            
        except Exception as e:
            logging.error(f"Failed to load fingerprints from database: {str(e)}")
    
    def save_fingerprint_to_db(self, hymn_id: int, fingerprint_b64: str):
        """Save fingerprint to database"""
        try:
            from models import Hymn
            from app import db
            
            hymn = Hymn.query.get(hymn_id)
            if hymn:
                hymn.fingerprint_data = fingerprint_b64
                hymn.fingerprinted = True
                db.session.commit()
                logging.info(f"Saved fingerprint for hymn: {hymn.title}")
                return True
            else:
                logging.error(f"Hymn with ID {hymn_id} not found")
                return False
                
        except Exception as e:
            logging.error(f"Failed to save fingerprint to database: {str(e)}")
            return False
    
    def get_audio_duration(self, filepath):
        """Get duration of audio file in seconds"""
        try:
            y, sr = librosa.load(filepath, sr=None)
            duration = librosa.get_duration(y=y, sr=sr)
            return round(duration, 2)
        except Exception as e:
            logging.error(f"Failed to get audio duration: {str(e)}")
            return None
    
    def _extract_speech_from_audio(self, filepath: str) -> str:
        """Extract speech/lyrics from audio using Whisper (optional feature)"""
        try:
            if not self.whisper_available or not self.whisper_model:
                logging.info("Speech recognition not available - using audio-only mode")
                return ""
            
            logging.info("Starting speech recognition...")
            # Transcribe audio with whisper - try multiple approaches
            result = self.whisper_model.transcribe(
                filepath, 
                language="el",  # Greek language
                initial_prompt="Βυζαντινός ύμνος, Χριστός Ανέστη, Σώσον κύριε, Ειδωμεν το φως",  # Hint for context
                word_timestamps=True,
                fp16=False  # Avoid FP16 warnings
            )
            
            # Extract text safely
            if isinstance(result, dict) and "text" in result:
                text = str(result["text"]).strip()
            else:
                text = ""
            
            # More aggressive speech detection
            if not text or len(text) < 3:
                logging.info("Whisper returned minimal text, trying again with different settings...")
                # Try again with no language constraint for better detection
                result2 = self.whisper_model.transcribe(filepath, fp16=False)
                if isinstance(result2, dict) and "text" in result2:
                    text2 = str(result2["text"]).strip()
                    if len(text2) > len(text):
                        text = text2
            
            if not text or len(text) < 3:
                logging.info("No meaningful speech detected by Whisper")
                return ""
            
            # Clean and normalize text
            text = self._normalize_greek_text(text)
            
            logging.info(f"Extracted speech: '{text[:100]}...' ({len(text)} chars)")
            return text
            
        except Exception as e:
            logging.warning(f"Speech recognition failed (not critical): {str(e)}")
            logging.info("Falling back to audio-only recognition")
            return ""
    
    def _normalize_greek_text(self, text: str) -> str:
        """Normalize Greek text for better matching"""
        try:
            import unicodedata
            
            # Convert to lowercase
            text = text.lower()
            
            # Remove accents and diacritics using Unicode normalization
            text = unicodedata.normalize('NFD', text)
            text = ''.join(char for char in text if unicodedata.category(char) != 'Mn')
            
            # Remove common punctuation
            import re
            text = re.sub(r'[.,;:!?\'"()\-\[\]]', ' ', text)
            
            # Remove extra whitespace
            text = ' '.join(text.split())
            
            return text
            
        except Exception as e:
            logging.error(f"Error normalizing Greek text: {str(e)}")
            return text.lower()
    
    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two text strings"""
        try:
            if not text1 or not text2:
                return 0.0
            
            # Normalize both texts
            text1_norm = self._normalize_greek_text(text1)
            text2_norm = self._normalize_greek_text(text2)
            
            # Calculate similarity using SequenceMatcher
            similarity = SequenceMatcher(None, text1_norm, text2_norm).ratio()
            
            # Bonus for exact word matches
            words1 = set(text1_norm.split())
            words2 = set(text2_norm.split())
            
            if words1 and words2:
                word_overlap = len(words1.intersection(words2)) / len(words1.union(words2))
                # Combine ratio similarity with word overlap
                similarity = similarity * 0.7 + word_overlap * 0.3
            
            return min(1.0, similarity)
            
        except Exception as e:
            logging.error(f"Error calculating text similarity: {str(e)}")
            return 0.0
