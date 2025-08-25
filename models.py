from app import db
from datetime import datetime
from sqlalchemy import Text, DateTime, String, Integer

class Hymn(db.Model):
    """Model for storing hymn metadata and fingerprints"""
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    chanter = db.Column(db.String(100), nullable=True)
    tone = db.Column(db.String(50), nullable=True)  # Ήχος
    source = db.Column(db.String(200), nullable=True)
    filename = db.Column(db.String(200), nullable=False)
    file_path = db.Column(db.String(500), nullable=False)
    duration = db.Column(db.Float, nullable=True)
    upload_date = db.Column(db.DateTime, default=datetime.utcnow)
    fingerprinted = db.Column(db.Boolean, default=False)
    fingerprint_data = db.Column(db.Text)  # Store fingerprint as text
    lyrics = db.Column(db.Text, nullable=True)  # Store hymn lyrics for text matching
    
    def __repr__(self):
        return f'<Hymn {self.title}>'
    
    def to_dict(self):
        return {
            'id': self.id,
            'title': self.title,
            'chanter': self.chanter,
            'tone': self.tone,
            'source': self.source,
            'filename': self.filename,
            'duration': self.duration,
            'upload_date': self.upload_date.isoformat() if self.upload_date else None,
            'fingerprinted': self.fingerprinted,
            'lyrics': self.lyrics
        }

class RecognitionHistory(db.Model):
    """Model for storing recognition attempts and results"""
    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    recognized_hymn_id = db.Column(db.Integer, db.ForeignKey('hymn.id'), nullable=True)
    confidence = db.Column(db.Float, nullable=True)
    query_duration = db.Column(db.Float, nullable=True)
    result_found = db.Column(db.Boolean, default=False)
    
    # Training/Correction fields
    correct_hymn_id = db.Column(db.Integer, db.ForeignKey('hymn.id'), nullable=True)
    user_corrected = db.Column(db.Boolean, default=False)
    correction_timestamp = db.Column(db.DateTime, nullable=True)
    audio_filename = db.Column(db.String(255), nullable=True)
    
    # Relationships
    recognized_hymn = db.relationship('Hymn', foreign_keys=[recognized_hymn_id], backref='recognition_history')
    correct_hymn = db.relationship('Hymn', foreign_keys=[correct_hymn_id], backref='corrections')
    
    def __repr__(self):
        return f'<RecognitionHistory {self.id}>'


class TrainingData(db.Model):
    """Model for storing user-labeled training samples"""
    id = db.Column(db.Integer, primary_key=True)
    hymn_id = db.Column(db.Integer, db.ForeignKey('hymn.id'), nullable=False)
    audio_filename = db.Column(db.String(255), nullable=False)
    pitch_features = db.Column(db.Text, nullable=True)  # JSON
    mel_features = db.Column(db.Text, nullable=True)    # JSON  
    user_labeled = db.Column(db.Boolean, default=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    confidence_boost = db.Column(db.Float, default=1.0)  # Learning factor
    
    # Relationship
    hymn = db.relationship('Hymn', backref='training_samples')
    
    def __repr__(self):
        return f'<TrainingData {self.id}: {self.hymn.title if self.hymn else "No Hymn"}>'
