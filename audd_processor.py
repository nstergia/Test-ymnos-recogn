import logging
import requests
import os
from typing import Dict, Optional
import tempfile

logging.basicConfig(level=logging.DEBUG)

class AudDProcessor:
    """
    AudD Music Recognition API integration
    Free tier: 300 requests/month
    """
    
    def __init__(self):
        self.api_url = "https://api.audd.io/"
        self.api_token = os.environ.get("AUDD_API_TOKEN", "test")  # Use 'test' for limited testing
        
    def recognize_from_file(self, audio_file_path: str) -> Dict:
        """
        Recognize music using AudD API from file path
        """
        try:
            # Prepare the request
            files = {
                'file': open(audio_file_path, 'rb')
            }
            data = {
                'api_token': self.api_token,
                'return': 'apple_music,spotify'  # Get additional metadata
            }
            
            logging.info(f"Sending file to AudD API: {audio_file_path}")
            
            # Make the API request
            response = requests.post(self.api_url, files=files, data=data, timeout=30)
            files['file'].close()  # Close the file
            
            if response.status_code == 200:
                result = response.json()
                return self._process_audd_response(result)
            else:
                logging.error(f"AudD API error: {response.status_code} - {response.text}")
                return {
                    'match_found': False,
                    'message': 'Σφάλμα API',
                    'confidence': 0.0,
                    'source': 'audd'
                }
                
        except Exception as e:
            logging.error(f"Error with AudD API: {e}")
            return {
                'match_found': False,
                'message': 'Σφάλμα σύνδεσης',
                'confidence': 0.0,
                'source': 'audd'
            }
    
    def recognize_from_blob(self, audio_blob: bytes) -> Dict:
        """
        Recognize music using AudD API from audio blob
        """
        try:
            # Save blob to temporary file
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                temp_file.write(audio_blob)
                temp_file_path = temp_file.name
            
            # Process the file
            result = self.recognize_from_file(temp_file_path)
            
            # Clean up
            os.unlink(temp_file_path)
            
            return result
            
        except Exception as e:
            logging.error(f"Error processing audio blob with AudD: {e}")
            return {
                'match_found': False,
                'message': 'Σφάλμα επεξεργασίας',
                'confidence': 0.0,
                'source': 'audd'
            }
    
    def _process_audd_response(self, response: Dict) -> Dict:
        """
        Process AudD API response into our standard format
        """
        try:
            if response.get('status') == 'success':
                result = response.get('result')
                
                if result and result != 'null':
                    # Extract song information
                    artist = result.get('artist', 'Άγνωστος καλλιτέχνης')
                    title = result.get('title', 'Άγνωστος τίτλος')
                    album = result.get('album', '')
                    release_date = result.get('release_date', '')
                    
                    # Calculate confidence (AudD doesn't provide confidence score)
                    # We'll use a high confidence since AudD is very accurate
                    confidence = 0.95
                    
                    # Format the message
                    song_info = f"{artist} - {title}"
                    if album:
                        song_info += f" (Album: {album})"
                    if release_date:
                        song_info += f" ({release_date})"
                    
                    logging.info(f"AudD recognized: {song_info}")
                    
                    return {
                        'match_found': True,
                        'artist': artist,
                        'title': title,
                        'album': album,
                        'release_date': release_date,
                        'song_info': song_info,
                        'confidence': confidence,
                        'message': f'🎵 {song_info}',
                        'source': 'audd',
                        'timecode': result.get('timecode', ''),
                        'song_link': result.get('song_link', ''),
                        'apple_music': result.get('apple_music', {}),
                        'spotify': result.get('spotify', {})
                    }
                else:
                    logging.info("AudD found no matches")
                    return {
                        'match_found': False,
                        'message': 'Δεν αναγνωρίστηκε από τη διεθνή βάση',
                        'confidence': 0.0,
                        'source': 'audd'
                    }
            else:
                # Handle API errors
                error_message = response.get('error', {}).get('error_message', 'Άγνωστο σφάλμα')
                error_code = response.get('error', {}).get('error_code', 'unknown')
                
                logging.error(f"AudD API error {error_code}: {error_message}")
                
                return {
                    'match_found': False,
                    'message': f'Σφάλμα API: {error_message}',
                    'confidence': 0.0,
                    'source': 'audd'
                }
                
        except Exception as e:
            logging.error(f"Error processing AudD response: {e}")
            return {
                'match_found': False,
                'message': 'Σφάλμα επεξεργασίας αποτελέσματος',
                'confidence': 0.0,
                'source': 'audd'
            }
    
    def get_stats(self) -> Dict:
        """Get processor statistics"""
        return {
            'api_url': self.api_url,
            'has_token': bool(self.api_token and self.api_token != 'test'),
            'status': 'ready'
        }