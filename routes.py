import os
import logging
from flask import render_template, request, jsonify, send_from_directory, flash, redirect, url_for
from werkzeug.utils import secure_filename
from app import app, db
from models import Hymn, RecognitionHistory, TrainingData
# from audio_processor import AudioProcessor  # OLD COMPLEX SYSTEM
import uuid
from datetime import datetime

# Initialize ROBUST audio processor for reliable Byzantine music recognition
from simple_enhanced_processor import SimpleEnhancedProcessor
from audd_processor import AudDProcessor

audio_processor = SimpleEnhancedProcessor()  # NEW: Simple enhanced multi-feature processor for Byzantine music
audd_processor = AudDProcessor()

# Load existing hymns into processor on startup
def load_hymns_on_startup():
    """Load hymns into simple enhanced processor"""
    import glob
    
    title_map = {
        '01 XRISTOS ANESTH': 'Χριστός Ανέστη',
        '02 AGIOS O THEOS': 'Άγιος ο Θεός',
        '03 THi YPERMAXWi': 'Τη Υπερμάχω',
        '04 H PARTHENOS SHMERON': 'Η Παρθένος Σήμερον',
        '05 EYLOGHTOS EI KYRIE': 'Ευλογητός ει Κύριε',
        '13 TAIS PRESBIAIS': 'Ταις Πρεσβείαις',
        '16 EIDOMEN TO FWS': 'Είδωμεν το φως',
        '17 SWSON KYRIE TON LAON SOY': 'Σώσον Κύριε τον λαόν σου',
        '32 KYRIE EKEKRAKSA': 'Κύριε εκέκραξα',
        '39 META PNEYMATWN DIKAIWN': 'Μετά πνευμάτων δικαίων'
    }
    
    wav_files = glob.glob('uploads/*.wav')
    loaded = 0
    hymn_id = 1
    
    # Load 5 specific hymns for balanced system
    target_hymns = [
        ('02_AGIOS_O_THEOS', 'Άγιος ο Θεός'),
        ('13_TAIS_PRESBIAIS', 'Ταις Πρεσβείαις'),
        ('16_EIDOMEN_TO_FWS', 'Είδωμεν το φως'),
        ('17_SWSON_KYRIE', 'Σώσον Κύριε τον λαόν σου'),
        ('05_EYLOGHTOS', 'Ευλογητός ει Κύριε')
    ]
    
    for key_pattern, title in target_hymns:
        # Find matching file
        matching_files = [f for f in wav_files if key_pattern in os.path.basename(f)]
        
        if matching_files:
            wav_file = matching_files[0]  # Take first match
            try:
                success = audio_processor.add_hymn(hymn_id, wav_file, title)
                if success:
                    loaded += 1
                    logging.info(f"Quick loaded hymn {hymn_id}: {title}")
            except Exception as e:
                logging.error(f"Failed to load {title}: {e}")
            
            hymn_id += 1
    
    return loaded

# Φόρτωση ύμνων στην εκκίνηση - balanced mode με 5 ύμνους

logging.info(f"Υμνωδός initialized with {load_hymns_on_startup()} hymns (balanced mode)")

ALLOWED_EXTENSIONS = {'wav', 'mp3', 'flac', 'ogg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    """Main page with the recording interface"""
    return render_template('index.html')

@app.route('/recognize', methods=['POST'])
def recognize_audio():
    """Endpoint for audio recognition"""
    try:
        logging.info("🎯 Recognition request received")
        # Ύμνοι ήδη φορτωμένοι στην εκκίνηση
        
        if 'audio' not in request.files:
            return jsonify({'error': 'Δεν βρέθηκε αρχείο ήχου'}), 400
        
        file = request.files['audio']
        if file.filename == '':
            return jsonify({'error': 'Δεν επιλέχθηκε αρχείο'}), 400
        
        # Debug logging for file info
        logging.info(f"Received file: filename='{file.filename}', content_type='{file.content_type}'")
        
        if file:
            # Check if it's a valid audio file or browser recording
            is_valid_audio = (
                # Explicit browser recording
                (file.filename == 'recording.wav') or
                # Valid audio filename
                (file.filename and file.filename != 'null' and allowed_file(file.filename)) or
                # Browser blob without proper filename but valid content
                (file.filename in ['null', '', None] and file.content_type in ['application/octet-stream', 'audio/wav', 'audio/mpeg', 'audio/mp3']) or
                # Explicit audio content type
                (file.content_type and file.content_type.startswith('audio/'))
            )
            
            if is_valid_audio:
                # Generate unique filename  
                filename = secure_filename(f"query_{uuid.uuid4().hex}.wav")
                filepath = os.path.join(app.config['RECORDINGS_FOLDER'], filename)
                file.save(filepath)
                
                # 🗳️ CONSENSUS RECOGNITION SYSTEM
                # Try AudD API first for general music recognition
                audd_result = audd_processor.recognize_from_file(filepath)
                
                if audd_result.get('match_found'):
                    # AudD found a match in international database
                    result = audd_result
                    logging.info(f"AudD recognition successful: {audd_result.get('song_info', 'Unknown')}")
                else:
                    # Fall back to Consensus Byzantine hymn recognition
                    logging.info(f"AudD found no matches, trying Consensus recognition for file: {os.path.basename(filepath)}")
                    try:
                        # Extra protection for problematic files
                        file_size = os.path.getsize(filepath)
                        logging.info(f"Processing file size: {file_size} bytes")
                        
                        if file_size < 1000:  # Too small
                            result = {'match_found': False, 'message': 'Πολύ μικρό αρχείο ήχου', 'confidence': 0.0}
                        elif file_size > 50_000_000:  # Too large  
                            result = {'match_found': False, 'message': 'Πολύ μεγάλο αρχείο ήχου', 'confidence': 0.0}
                        else:
                            result = audio_processor.consensus_recognition(filepath)
                    except Exception as e:
                        logging.error(f"Consensus recognition error: {e}")
                        import traceback
                        logging.error(f"Full traceback: {traceback.format_exc()}")
                        result = {'match_found': False, 'message': 'Σφάλμα αναγνώρισης', 'confidence': 0.0, 'error': str(e)}
                    # result already has source from processor
                
                # Convert hymn_id to hymn title for Enhanced Multi-Feature System AND DTW  
                if result.get('match_found') and 'hymn_id' in result and result.get('source') in ['simple_enhanced_multifeature', 'advanced_byzantine_dtw', 'consensus_recognition']:
                    # Get hymn details directly from the Enhanced processor database
                    hymn_title = "Άγνωστος Ύμνος"
                    hymn_tone = None
                    hymn_duration = None
                    hymn_source = None
                    hymn_lyrics = None
                    
                    if hasattr(audio_processor, 'hymn_database') and result['hymn_id'] in audio_processor.hymn_database:
                        hymn_data = audio_processor.hymn_database[result['hymn_id']]
                        hymn_title = hymn_data['title']
                        
                        # Get tone, duration, source and lyrics from database
                        try:
                            hymn_record = Hymn.query.filter_by(title=hymn_title).first()
                            if hymn_record:
                                hymn_tone = hymn_record.tone
                                hymn_duration = hymn_record.duration
                                hymn_source = hymn_record.source
                                hymn_lyrics = hymn_record.lyrics
                        except Exception as e:
                            logging.error(f"Error fetching hymn details: {e}")
                            hymn_source = None
                            hymn_lyrics = None
                    
                    result['hymn_title'] = hymn_title
                    result['hymn_tone'] = hymn_tone
                    result['hymn_duration'] = hymn_duration
                    result['hymn_source'] = hymn_source
                    result['hymn_lyrics'] = hymn_lyrics
                    logging.info(f"Enhanced recognition: {hymn_title} with {result.get('confidence', 0)*100:.1f}% confidence")
                
                # Save query audio for potential training
                audio_filename = secure_filename(f"query_{uuid.uuid4().hex[:8]}.wav") 
                query_filepath = os.path.join('recordings', audio_filename)
                
                try:
                    # Save the query audio for training purposes
                    audio_data = file.read()
                    file.seek(0)  # Reset for processing
                    with open(query_filepath, 'wb') as f:
                        f.write(audio_data)
                except:
                    audio_filename = None  # If save fails, continue without filename
                
                # Log recognition attempt
                history_entry = RecognitionHistory()
                history_entry.query_duration = float(result.get('duration', 0.0))
                history_entry.result_found = result.get('match_found', False)
                history_entry.audio_filename = audio_filename
                
                if result.get('match_found'):
                    # For CNN Byzantine hymns
                    if result.get('source') == 'cnn_melspectrogram' and 'hymn' in result:
                        hymn = Hymn.query.filter_by(title=result['hymn']['title']).first()
                        if hymn:
                            history_entry.recognized_hymn_id = hymn.id
                    # For external API results, store confidence
                    history_entry.confidence = float(result.get('confidence', 0.0))
                
                db.session.add(history_entry)
                db.session.commit()
                
                # Clean up temporary file
                try:
                    os.remove(filepath)
                except OSError:
                    pass
                
                return jsonify(result)
            else:
                return jsonify({'error': 'Μη υποστηριζόμενος τύπος αρχείου'}), 400
        else:
            return jsonify({'error': 'Δεν υπάρχει έγκυρο αρχείο'}), 400
        
    except Exception as e:
        logging.error(f"Recognition error: {str(e)}")
        return jsonify({'error': 'Σφάλμα κατά την αναγνώριση'}), 500

@app.route('/upload', methods=['GET', 'POST'])
def upload_hymn():
    """Endpoint for uploading new hymns"""
    if request.method == 'GET':
        hymns = Hymn.query.order_by(Hymn.upload_date.desc()).all()
        return render_template('upload.html', hymns=hymns)
    
    try:
        # Check if file is present
        if 'audio_file' not in request.files:
            return jsonify({'error': 'Δεν βρέθηκε αρχείο ήχου'}), 400
        
        file = request.files['audio_file']
        if file.filename == '':
            return jsonify({'error': 'Δεν επιλέχθηκε αρχείο'}), 400
        
        # Get metadata
        title = request.form.get('title', '').strip()
        chanter = request.form.get('chanter', '').strip()
        tone = request.form.get('tone', '').strip()
        source = request.form.get('source', '').strip()
        
        if not title:
            return jsonify({'error': 'Ο τίτλος είναι υποχρεωτικός'}), 400
        
        if file and allowed_file(file.filename):
            # Save file to uploads/ directory (same as existing hymns)
            filename = secure_filename(f"{uuid.uuid4().hex}_{file.filename}")
            upload_dir = 'uploads'  # Same directory as existing hymns
            if not os.path.exists(upload_dir):
                os.makedirs(upload_dir)
            filepath = os.path.join(upload_dir, filename)
            file.save(filepath)
            
            # Extract duration for metadata
            try:
                import soundfile as sf
                with sf.SoundFile(filepath) as f:
                    duration = len(f) / f.samplerate
            except:
                duration = None
            
            # Create hymn record
            hymn = Hymn()
            hymn.title = title
            hymn.chanter = chanter if chanter else None
            hymn.tone = tone if tone else None
            hymn.source = source if source else None
            hymn.filename = filename
            hymn.file_path = filepath
            hymn.duration = duration
            
            db.session.add(hymn)
            db.session.commit()
            
            # Add hymn to ML audio processor
            try:
                success = audio_processor.add_hymn(hymn.id, filepath, title)
                if success:
                    hymn.fingerprinted = True
                    logging.info(f"Successfully added hymn to ML processor: {title}")
                else:
                    hymn.fingerprinted = False
                    logging.error(f"Failed to extract features for hymn: {title}")
            except Exception as e:
                hymn.fingerprinted = False
                logging.error(f"Error adding hymn to processor: {title}: {str(e)}")
            
            db.session.commit()
            
            training_status = "εκπαιδεύτηκε επιτυχώς" if hymn.fingerprinted else "καταχωρήθηκε αλλά δεν εκπαιδεύτηκε"
            
            return jsonify({
                'success': True,
                'message': f'Ο ύμνος "{title}" {training_status}',
                'hymn': hymn.to_dict(),
                'trained': hymn.fingerprinted
            })
        
        return jsonify({'error': 'Μη υποστηριζόμενος τύπος αρχείου'}), 400
        
    except Exception as e:
        logging.error(f"Upload error: {str(e)}")
        return jsonify({'error': 'Σφάλμα κατά την καταχώρηση'}), 500

@app.route('/hymns')
def list_hymns():
    """API endpoint to list all hymns"""
    hymns = Hymn.query.order_by(Hymn.upload_date.desc()).all()
    return jsonify([hymn.to_dict() for hymn in hymns])

@app.route('/hymns/<int:hymn_id>/play')
def play_hymn(hymn_id):
    """Serve audio file for playback"""
    hymn = Hymn.query.get_or_404(hymn_id)
    return send_from_directory(app.config['UPLOAD_FOLDER'], hymn.filename)

@app.route('/history')
def recognition_history():
    """Get recognition history"""
    history = RecognitionHistory.query.order_by(RecognitionHistory.timestamp.desc()).limit(50).all()
    history_data = []
    
    for entry in history:
        entry_data = {
            'id': entry.id,
            'timestamp': entry.timestamp.isoformat(),
            'result_found': entry.result_found,
            'confidence': entry.confidence,
            'query_duration': entry.query_duration
        }
        
        if entry.recognized_hymn:
            entry_data['recognized_hymn'] = entry.recognized_hymn.to_dict()
        
        history_data.append(entry_data)
    
    return jsonify(history_data)

@app.route('/reindex_hymns', methods=['POST'])
def reindex_hymns():
    """Re-fingerprint all existing hymns"""
    try:
        hymns = Hymn.query.all()
        success_count = 0
        total_count = len(hymns)
        
        for hymn in hymns:
            if hymn.file_path and os.path.exists(hymn.file_path):
                try:
                    success = audio_processor.add_hymn(hymn.id, hymn.file_path, hymn.title)
                    if success:
                        hymn.fingerprinted = True
                        success_count += 1
                        logging.info(f"Added to ML processor: {hymn.title}")
                    else:
                        hymn.fingerprinted = False
                        logging.warning(f"Failed to extract features for: {hymn.title}")
                except Exception as e:
                    logging.error(f"Error processing {hymn.title}: {str(e)}")
                    hymn.fingerprinted = False
            else:
                logging.warning(f"File not found for hymn: {hymn.title}")
                hymn.fingerprinted = False
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': f'Επαναδημιουργήθηκαν ML models για {success_count}/{total_count} ύμνους',
            'success_count': success_count,
            'total_count': total_count
        })
        
    except Exception as e:
        logging.error(f"Reindexing failed: {str(e)}")
        return jsonify({'error': f'Σφάλμα επαναδημιουργίας: {str(e)}'}), 500

@app.route('/delete_hymn/<int:hymn_id>', methods=['DELETE'])
def delete_hymn(hymn_id):
    """Delete hymn and its audio file to free space"""
    try:
        hymn = Hymn.query.get_or_404(hymn_id)
        
        # Delete audio file if exists
        if hymn.file_path and os.path.exists(hymn.file_path):
            try:
                os.remove(hymn.file_path)
                logging.info(f"Deleted audio file: {hymn.file_path}")
            except Exception as e:
                logging.warning(f"Could not delete file {hymn.file_path}: {e}")
        
        # Remove from ML processor
        if hymn_id in audio_processor.hymn_database:
            del audio_processor.hymn_database[hymn_id]
            logging.info(f"Removed hymn {hymn_id} from ML processor")
        
        # Delete from database
        title = hymn.title
        db.session.delete(hymn)
        db.session.commit()
        
        return jsonify({
            'success': True, 
            'message': f'Ο ύμνος "{title}" διαγράφηκε επιτυχώς'
        })
        
    except Exception as e:
        logging.error(f"Error deleting hymn {hymn_id}: {str(e)}")
        return jsonify({'error': 'Σφάλμα κατά τη διαγραφή'}), 500

@app.route('/cleanup_recordings', methods=['POST'])
def cleanup_recordings():
    """Clean up old query recordings to free server space"""
    try:
        recordings_dir = app.config['RECORDINGS_FOLDER']
        if not os.path.exists(recordings_dir):
            return jsonify({'success': True, 'message': 'Δεν υπάρχουν ηχογραφήσεις για καθαρισμό'})
        
        deleted_count = 0
        total_size = 0
        
        for filename in os.listdir(recordings_dir):
            if filename.startswith('query_') and filename.endswith('.wav'):
                filepath = os.path.join(recordings_dir, filename)
                try:
                    file_size = os.path.getsize(filepath)
                    os.remove(filepath)
                    deleted_count += 1
                    total_size += file_size
                    logging.info(f"Deleted query recording: {filename}")
                except Exception as e:
                    logging.warning(f"Could not delete {filename}: {e}")
        
        size_mb = total_size / (1024 * 1024)
        return jsonify({
            'success': True,
            'message': f'Διαγράφηκαν {deleted_count} ηχογραφήσεις ({size_mb:.1f} MB)'
        })
        
    except Exception as e:
        logging.error(f"Error cleaning up recordings: {str(e)}")
        return jsonify({'error': 'Σφάλμα κατά τον καθαρισμό'}), 500

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'Το αρχείο είναι πολύ μεγάλο'}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Δεν βρέθηκε'}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Εσωτερικό σφάλμα διακομιστή'}), 500

@app.route('/force_reload_hymns', methods=['POST'])
def force_reload_hymns():
    """Force reload all hymns into processor"""
    try:
        # Clear existing database
        audio_processor.hymn_database.clear()
        
        # Reload hymns
        loaded_count = load_hymns_on_startup()
        hymn_count = len(audio_processor.hymn_database)
        
        logging.info(f"Force reloaded {hymn_count} hymns")
        
        return jsonify({
            'success': True,
            'loaded': hymn_count,
            'message': f'Επανεφορτώθηκαν {hymn_count} ύμνοι'
        })
    except Exception as e:
        logging.error(f"Force reload failed: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# === TRAINING SYSTEM ROUTES ===

@app.route('/correct_recognition', methods=['POST'])
def correct_recognition():
    """Διόρθωση λανθασμένης αναγνώρισης"""
    try:
        data = request.get_json()
        history_id = data.get('history_id')
        correct_hymn_id = data.get('correct_hymn_id')
        
        # Βρες το recognition record
        history = RecognitionHistory.query.get(history_id)
        if not history:
            return jsonify({'error': 'Δεν βρέθηκε η αναγνώριση'}), 404
            
        # Αποθήκευσε τη διόρθωση
        history.correct_hymn_id = correct_hymn_id
        history.user_corrected = True
        history.correction_timestamp = datetime.utcnow()
        
        # Δημιούργησε training data από τη διόρθωση
        if history.audio_filename:
            training_data = TrainingData()
            training_data.hymn_id = correct_hymn_id
            training_data.audio_filename = history.audio_filename
            training_data.user_labeled = True
            training_data.confidence_boost = 1.2
            db.session.add(training_data)
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Διόρθωση αποθηκεύτηκε - το σύστημα θα μάθει!'
        })
        
    except Exception as e:
        logging.error(f"Correction error: {e}")
        return jsonify({'error': 'Σφάλμα διόρθωσης'}), 500


@app.route('/training_mode')
def training_mode():
    """Σελίδα εκπαίδευσης συστήματος"""
    hymns = Hymn.query.all()
    recent_recognitions = RecognitionHistory.query.order_by(
        RecognitionHistory.timestamp.desc()
    ).limit(20).all()
    
    return render_template('training.html', 
                         hymns=hymns, 
                         recent_recognitions=recent_recognitions)


@app.route('/upload_training_sample', methods=['POST'])
def upload_training_sample():
    """Ανέβασμα νέου training sample"""
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'Δεν βρέθηκε αρχείο ήχου'}), 400
            
        audio_file = request.files['audio']
        hymn_id = request.form.get('hymn_id')
        
        if not hymn_id:
            return jsonify({'error': 'Δεν επιλέχθηκε ύμνος'}), 400
            
        if audio_file.filename == '':
            return jsonify({'error': 'Δεν επιλέχθηκε αρχείο'}), 400
            
        if audio_file and allowed_file(audio_file.filename):
            # Αποθήκευσε το αρχείο
            filename = secure_filename(f"training_{uuid.uuid4().hex[:8]}_{audio_file.filename}")
            filepath = os.path.join('recordings', filename)
            audio_file.save(filepath)
            
            # Δημιούργησε training record
            training_data = TrainingData()
            training_data.hymn_id = int(hymn_id)
            training_data.audio_filename = filename
            training_data.user_labeled = True
            training_data.confidence_boost = 1.5
            db.session.add(training_data)
            db.session.commit()
            
            # Προσπάθησε να ενσωματώσεις στο σύστημα
            try:
                hymn = Hymn.query.get(hymn_id)
                if hymn:
                    message = f'Training sample προστέθηκε για "{hymn.title}"'
                else:
                    message = 'Training sample αποθηκεύτηκε'
            except:
                message = 'Training sample αποθηκεύτηκε (θα ενσωματωθεί στην επόμενη επανεκκίνηση)'
                
            return jsonify({
                'success': True,
                'message': message
            })
        
        return jsonify({'error': 'Μη έγκυρο αρχείο'}), 400
            
    except Exception as e:
        logging.error(f"Training upload error: {e}")
        return jsonify({'error': 'Σφάλμα ανεβάσματος'}), 500


@app.route('/get_training_stats')
def get_training_stats():
    """Στατιστικά εκπαίδευσης"""
    try:
        total_corrections = RecognitionHistory.query.filter_by(user_corrected=True).count()
        total_training_samples = TrainingData.query.count()
        recent_errors = RecognitionHistory.query.filter(
            RecognitionHistory.user_corrected == True
        ).order_by(RecognitionHistory.correction_timestamp.desc()).limit(10).all()
        
        error_stats = {}
        for record in recent_errors:
            if record.recognized_hymn and record.correct_hymn:
                key = f"{record.recognized_hymn.title} → {record.correct_hymn.title}"
                error_stats[key] = error_stats.get(key, 0) + 1
        
        return jsonify({
            'total_corrections': total_corrections,
            'total_training_samples': total_training_samples,
            'common_errors': error_stats,
            'message': f'Το σύστημα έχει μάθει από {total_corrections} διορθώσεις'
        })
        
    except Exception as e:
        logging.error(f"Stats error: {e}")
        return jsonify({'error': 'Σφάλμα στατιστικών'}), 500

@app.route('/train_new_hymn', methods=['POST'])
def train_new_hymn():
    """Εκπαίδευση νέου ύμνου με real-time features analysis"""
    try:
        # Check files
        if 'audio' not in request.files:
            return jsonify({'error': 'Δεν βρέθηκε αρχείο ήχου'}), 400
            
        audio_file = request.files['audio']
        if audio_file.filename == '':
            return jsonify({'error': 'Δεν επιλέχθηκε αρχείο'}), 400
            
        # Get metadata
        title = request.form.get('title', '').strip()
        chanter = request.form.get('chanter', '').strip()
        tone = request.form.get('tone', '').strip()
        source = request.form.get('source', '').strip()
        
        if not title:
            return jsonify({'error': 'Ο τίτλος είναι υποχρεωτικός'}), 400
            
        if not allowed_file(audio_file.filename):
            return jsonify({'error': 'Μη υποστηριζόμενος τύπος αρχείου'}), 400
            
        # Save file - use uploads folder consistently  
        filename = secure_filename(f"{uuid.uuid4().hex}_{audio_file.filename}")
        upload_dir = 'uploads'
        if not os.path.exists(upload_dir):
            os.makedirs(upload_dir)
        filepath = os.path.join(upload_dir, filename)
        audio_file.save(filepath)
        
        # Extract features using Simple Enhanced Processor
        features = audio_processor.extract_simple_features(filepath)
        
        if features is None:
            return jsonify({'error': 'Αποτυχία εξαγωγής χαρακτηριστικών'}), 500
            
        # Get duration
        try:
            import soundfile as sf
            with sf.SoundFile(filepath) as f:
                duration = len(f) / f.samplerate
        except:
            duration = None
            
        # Create hymn record
        hymn = Hymn()
        hymn.title = title
        hymn.chanter = chanter if chanter else None
        hymn.tone = tone if tone else None
        hymn.source = source if source else None
        hymn.filename = filename
        hymn.file_path = filepath
        hymn.duration = duration
        hymn.fingerprinted = True  # Mark as processed
        
        db.session.add(hymn)
        db.session.commit()
        
        # Add to audio processor (for recognition)
        success = audio_processor.add_hymn(hymn.id, filepath, title)
        
        # Create training data record
        training_data = TrainingData()
        training_data.hymn_id = hymn.id
        training_data.audio_filename = filename
        training_data.user_labeled = True
        training_data.confidence_boost = 1.3
        db.session.add(training_data)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': f'Ύμνος "{title}" εκπαιδεύτηκε επιτυχώς!',
            'hymn_id': hymn.id,
            'features': features,
            'duration': duration,
            'processor_success': success
        })
        
    except Exception as e:
        logging.error(f"New hymn training error: {e}")
        return jsonify({'error': f'Σφάλμα εκπαίδευσης: {str(e)}'}), 500

@app.route('/analyze_audio_features', methods=['POST'])
def analyze_audio_features():
    """Real-time audio features analysis για preview"""
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'Δεν βρέθηκε αρχείο ήχου'}), 400
            
        audio_file = request.files['audio']
        if audio_file.filename == '':
            return jsonify({'error': 'Δεν επιλέχθηκε αρχείο'}), 400
            
        # Create temporary file
        temp_filename = f"temp_analysis_{uuid.uuid4().hex}.wav"
        temp_filepath = os.path.join('recordings', temp_filename)
        audio_file.save(temp_filepath)
        
        # Extract features
        features = audio_processor.extract_simple_features(temp_filepath)
        
        # Clean up
        try:
            os.remove(temp_filepath)
        except:
            pass
            
        if features is None:
            return jsonify({'error': 'Αποτυχία ανάλυσης χαρακτηριστικών'}), 500
            
        return jsonify({
            'success': True,
            'features': features
        })
        
    except Exception as e:
        logging.error(f"Features analysis error: {e}")
        return jsonify({'error': 'Σφάλμα ανάλυσης'}), 500

@app.route('/reload_all_hymns', methods=['POST'])
def reload_all_hymns():
    """Φόρτωση όλων των ύμνων στο σύστημα αναγνώρισης"""
    try:
        global audio_processor
        
        # Get all hymns from database
        hymns = Hymn.query.filter_by(fingerprinted=True).all()
        
        # Clear current database
        audio_processor.hymn_database = {}
        
        loaded_count = 0
        for hymn in hymns:
            if hymn.file_path and os.path.exists(hymn.file_path):
                success = audio_processor.add_hymn(hymn.id, hymn.file_path, hymn.title)
                if success:
                    loaded_count += 1
                    logging.info(f"Loaded hymn {hymn.id}: {hymn.title}")
        
        return jsonify({
            'success': True,
            'message': f'Φορτώθηκαν {loaded_count} ύμνοι στο σύστημα αναγνώρισης',
            'total_hymns': len(hymns),
            'loaded_hymns': loaded_count
        })
        
    except Exception as e:
        logging.error(f"Reload hymns error: {e}")
        return jsonify({'error': 'Σφάλμα φόρτωσης ύμνων'}), 500
