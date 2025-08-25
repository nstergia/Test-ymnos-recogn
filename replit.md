# Overview

Υμνωδός (Ymnodos) is a web application for recognizing Byzantine hymns using audio fingerprinting technology. The application allows users to record audio samples and identify matching hymns from a pre-loaded database. Built with Flask and using the Dejavu audio fingerprinting library, it provides a specialized tool for Byzantine music recognition and cataloging.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Backend Framework
The application uses Flask as the primary web framework with SQLAlchemy for database operations. The architecture follows a traditional MVC pattern with separate modules for models, routes, and business logic.

## Database Design
The system uses SQLAlchemy with a dual-database approach:
- **Primary Database**: SQLite (with PostgreSQL support) for application data including hymn metadata and recognition history
- **Dejavu Database**: Separate PostgreSQL database for audio fingerprints and matching algorithms

Key models include:
- `Hymn`: Stores hymn metadata (title, chanter, tone, source, file paths)
- `RecognitionHistory`: Tracks recognition attempts and results with confidence scores

## Audio Processing Architecture
The `AudioProcessor` class handles audio fingerprinting and recognition using the Dejavu library. It includes:
- Audio format normalization using librosa and soundfile
- Fallback database configuration (PostgreSQL primary, SQLite fallback)
- Integration with Dejavu's FileRecognizer for audio matching

## Frontend Architecture
The frontend uses a single-page application approach with:
- Bootstrap 5 for responsive UI components
- Custom CSS with Byzantine-themed styling (gold and blue color scheme)
- Vanilla JavaScript for audio recording and API interactions
- WebRTC MediaRecorder API for browser-based audio capture

## File Upload System
Configures file upload handling with:
- 50MB maximum file size limit
- Support for multiple audio formats (WAV, MP3, FLAC, OGG)
- Secure filename handling and unique file naming
- Local filesystem storage in uploads directory

## Session Management
Uses Flask's built-in session handling with environment-based secret key configuration for production security.

# External Dependencies

## Audio Processing Libraries
- **Dejavu**: Core audio fingerprinting and recognition engine
- **librosa**: Audio analysis and feature extraction
- **soundfile**: Audio file I/O operations

## Database Systems
- **PostgreSQL**: Primary database for Dejavu fingerprint storage
- **SQLite**: Fallback database and default for application data

## Frontend Libraries
- **Bootstrap 5**: UI framework for responsive design
- **Font Awesome**: Icon library for user interface elements

## Python Web Stack
- **Flask**: Web application framework
- **SQLAlchemy**: Database ORM and query builder
- **Werkzeug**: WSGI utilities and secure filename handling

## Browser APIs
- **MediaRecorder API**: For capturing audio directly in the browser
- **getUserMedia API**: For microphone access and audio streaming

## Infrastructure
- **ProxyFix**: Werkzeug middleware for handling proxy headers in production deployments

# Recent Changes

## August 23, 2025
- **Card Redesign**: Completely redesigned recognition card with organized sections matching reference image design
- **Enhanced Metadata**: Added detailed hymn descriptions, liturgical categories, and comprehensive information 
- **Color Scheme Update**: Changed from green to blue theme with orange/gold accent colors for better readability
- **UI Improvements**: 
  - Orange title with bold font weight (fw-800) and confidence badge
  - Two-column layout for tone and chanter information
  - Organized sections: "Τμήμα Ακολουθίας", "Πηγή", "Περιγραφή"
  - Scrollable description area with custom scrollbar styling
- **Mobile Responsive**: Verified full mobile compatibility and responsive design
- **Backend Enhancement**: Extended DTW recognition to include full metadata support
- **Clean Display**: Removed technical prefixes for user-friendly result presentation

The system now features a sophisticated recognition card with comprehensive hymn information and works seamlessly across desktop and mobile devices.