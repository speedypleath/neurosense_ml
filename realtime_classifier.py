#!/usr/bin/env python3
"""
Real-time emotion recognition classifier for deployment.
Load pre-trained models and classify EEG epochs in real-time applications.
"""

import numpy as np
import pickle
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class RealtimeEmotionClassifier:
    """
    Real-time emotion recognition classifier using pre-trained NeuroSense models
    """
    
    def __init__(self, model_path="./models/neurosense_emotion_model.pkl"):
        """
        Initialize the real-time classifier
        
        Parameters:
        model_path: str - Path to the saved model file
        """
        self.model_path = model_path
        self.model_package = None
        self.ml_model = None
        self.preprocessing_info = None
        self.quadrant_names = {1: "Happy", 2: "Angry", 3: "Sad", 4: "Relaxed"}
        
        # Load the trained model
        self.load_model()
    
    def load_model(self):
        """Load the pre-trained model from file"""
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        print(f"📁 Loading pre-trained model from {self.model_path}")
        
        with open(self.model_path, 'rb') as f:
            self.model_package = pickle.load(f)
        
        self.ml_model = self.model_package['ml_model']
        self.preprocessing_info = self.model_package['preprocessing_info']
        
        print("✅ Model loaded successfully!")
        print(f"📊 Training date: {self.model_package['timestamp']}")
        print(f"📊 Trained on {self.model_package['training_summary']['total_epochs']} epochs")
        print(f"📊 From {self.model_package['training_summary']['unique_subjects']} subjects")
    
    def preprocess_epoch(self, eeg_epoch):
        """
        Preprocess a single EEG epoch for classification
        
        Parameters:
        eeg_epoch: np.array - EEG data with shape (channels, timepoints) or (timepoints, channels)
        
        Returns:
        np.array: Preprocessed epoch ready for classification
        """
        # Ensure correct shape: (channels, timepoints)
        if eeg_epoch.shape[0] > eeg_epoch.shape[1]:
            eeg_epoch = eeg_epoch.T
        
        # Validate channel count
        expected_channels = len(self.preprocessing_info['channels'])
        if eeg_epoch.shape[0] != expected_channels:
            raise ValueError(f"Expected {expected_channels} channels, got {eeg_epoch.shape[0]}")
        
        # Validate timepoints (should be close to expected length)
        expected_timepoints = self.preprocessing_info['timepoints']
        actual_timepoints = eeg_epoch.shape[1]
        
        if actual_timepoints < expected_timepoints:
            # Pad with zeros if too short
            padding = expected_timepoints - actual_timepoints
            eeg_epoch = np.pad(eeg_epoch, ((0, 0), (0, padding)), mode='constant')
        elif actual_timepoints > expected_timepoints:
            # Truncate if too long
            eeg_epoch = eeg_epoch[:, :expected_timepoints]
        
        # Add batch dimension: (1, channels, timepoints)
        eeg_epoch = eeg_epoch[np.newaxis, :]
        
        # Convert to MiniRocket format: (1, timepoints, channels)
        eeg_epoch = self.ml_model.prepare_time_series_data(eeg_epoch)
        
        return eeg_epoch
    
    def predict_emotion(self, eeg_epoch, return_probabilities=False):
        """
        Predict emotion from a single EEG epoch
        
        Parameters:
        eeg_epoch: np.array - EEG data with shape (channels, timepoints) or (timepoints, channels)
        return_probabilities: bool - Whether to return class probabilities
        
        Returns:
        dict: Emotion predictions for each quadrant
        """
        # Preprocess the epoch
        X = self.preprocess_epoch(eeg_epoch)
        
        # Get predictions from all quadrant models
        predictions = {}
        
        for quadrant in [1, 2, 3, 4]:
            model_key = f'quadrant_{quadrant}'
            if model_key in self.ml_model.results and 'final_model' in self.ml_model.results[model_key]:
                quadrant_name = self.quadrant_names[quadrant]
                final_model = self.ml_model.results[model_key]['final_model']
                
                # Make prediction
                binary_pred = final_model.predict(X)[0]
                pred_proba = final_model.predict_proba(X)[0]
                
                # Get confidence (probability of positive class)
                confidence = pred_proba[1] if len(pred_proba) > 1 else pred_proba[0]
                
                predictions[quadrant_name] = {
                    'quadrant': quadrant,
                    'binary_prediction': binary_pred,
                    'confidence': confidence
                }
                
                if return_probabilities:
                    predictions[quadrant_name]['probabilities'] = pred_proba.tolist()
        
        return predictions
    
    def predict_dominant_emotion(self, eeg_epoch):
        """
        Predict the dominant emotion (highest confidence quadrant)
        
        Parameters:
        eeg_epoch: np.array - EEG data
        
        Returns:
        dict: Dominant emotion prediction
        """
        predictions = self.predict_emotion(eeg_epoch, return_probabilities=True)
        
        # Find the quadrant with highest confidence
        best_emotion = None
        best_confidence = 0
        
        for emotion_name, pred_data in predictions.items():
            if pred_data['confidence'] > best_confidence:
                best_confidence = pred_data['confidence']
                best_emotion = emotion_name
        
        return {
            'emotion': best_emotion,
            'confidence': best_confidence,
            'quadrant': predictions[best_emotion]['quadrant'] if best_emotion else None,
            'all_predictions': predictions
        }
    
    def get_model_info(self):
        """Get information about the loaded model"""
        if not self.model_package:
            return None
        
        return {
            'model_path': self.model_path,
            'training_date': self.model_package['timestamp'],
            'preprocessing_info': self.preprocessing_info,
            'training_summary': self.model_package['training_summary'],
            'performance': self.model_package['model_performance']
        }
    
    def validate_input(self, eeg_epoch):
        """
        Validate that input EEG epoch meets requirements
        
        Parameters:
        eeg_epoch: np.array - EEG data to validate
        
        Returns:
        tuple: (is_valid, error_message)
        """
        if not isinstance(eeg_epoch, np.ndarray):
            return False, "Input must be a numpy array"
        
        if len(eeg_epoch.shape) != 2:
            return False, "Input must be 2D array (channels, timepoints) or (timepoints, channels)"
        
        expected_channels = len(self.preprocessing_info['channels'])
        
        # Check if either dimension matches expected channels
        if eeg_epoch.shape[0] != expected_channels and eeg_epoch.shape[1] != expected_channels:
            return False, f"One dimension must be {expected_channels} channels, got shape {eeg_epoch.shape}"
        
        # Check for reasonable timepoint count
        min_timepoints = 256  # 1 second at 256 Hz
        max_timepoints = expected_channels
        actual_timepoints = max(eeg_epoch.shape)
        
        if actual_timepoints < min_timepoints:
            return False, f"Need at least {min_timepoints} timepoints, got {actual_timepoints}"
        
        return True, "Valid input"

def example_usage():
    """Example of how to use the RealtimeEmotionClassifier"""
    print("🧪 RealtimeEmotionClassifier Example Usage")
    print("=" * 50)
    
    try:
        # Initialize classifier
        classifier = RealtimeEmotionClassifier()
        
        # Display model info
        model_info = classifier.get_model_info()
        if model_info:
            print(f"📊 Model trained on: {model_info['training_date']}")
            print(f"📊 Channels: {model_info['preprocessing_info']['channels']}")
            print(f"📊 Sampling rate: {model_info['preprocessing_info']['sampling_rate']} Hz")
            print(f"📊 Expected timepoints: {model_info['preprocessing_info']['timepoints']}")
        
        # Create dummy EEG data for testing
        print("\\n🧪 Testing with dummy EEG data...")
        channels = 4  # AF7, AF8, TP9, TP10
        timepoints = 1280  # 5 seconds at 256 Hz
        dummy_eeg = np.random.randn(channels, timepoints) * 1e-5  # Realistic EEG amplitude
        
        # Validate input
        is_valid, message = classifier.validate_input(dummy_eeg)
        print(f"   Input validation: {message}")
        
        if is_valid:
            # Make prediction
            prediction = classifier.predict_dominant_emotion(dummy_eeg)
            print(f"   Dominant emotion: {prediction['emotion']}")
            print(f"   Confidence: {prediction['confidence']:.3f}")
        
        print("✅ Example completed successfully!")
        
    except FileNotFoundError:
        print("❌ Model file not found. Please run train_full_model.py first.")
    except Exception as e:
        print(f"❌ Example failed: {str(e)}")

if __name__ == "__main__":
    example_usage()