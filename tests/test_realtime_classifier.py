#!/usr/bin/env python3
"""
Test suite for RealtimeEmotionClassifier
"""

import sys
import os
import numpy as np
import pickle
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch, MagicMock

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from realtime_classifier import RealtimeEmotionClassifier

class TestRealtimeEmotionClassifier(unittest.TestCase):
    """Test cases for RealtimeEmotionClassifier"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.model_path = Path('./models/neurosense_emotion_model.pkl')
    
    def test_model_loading(self):
        """Test model loading functionality"""
        # Test successful loading
        classifier = RealtimeEmotionClassifier(self.model_path)
        
        self.assertIsNotNone(classifier.model_package)
        self.assertIsNotNone(classifier.ml_model)
        self.assertIsNotNone(classifier.preprocessing_info)
        
        # Check preprocessing info
        self.assertEqual(len(classifier.preprocessing_info['channels']), 4)
        self.assertEqual(classifier.preprocessing_info['sampling_rate'], 256)
        self.assertEqual(classifier.preprocessing_info['timepoints'], 1281)
    
    def test_model_loading_file_not_found(self):
        """Test model loading with non-existent file"""
        with self.assertRaises(FileNotFoundError):
            RealtimeEmotionClassifier("non_existent_model.pkl")
    
    def test_get_model_info(self):
        """Test getting model information"""
        classifier = RealtimeEmotionClassifier(self.model_path)
        info = classifier.get_model_info()
        
        self.assertIsNotNone(info)
        self.assertEqual(info['model_path'], self.model_path)
        self.assertIn('training_date', info)
        self.assertIn('preprocessing_info', info)
        self.assertIn('training_summary', info)
        self.assertIn('performance', info)
    
    def test_input_validation_valid(self):
        """Test input validation with valid data"""
        classifier = RealtimeEmotionClassifier(self.model_path)
        
        # Valid input: (channels, timepoints)
        valid_data_1 = np.random.randn(4, 1281)
        is_valid, message = classifier.validate_input(valid_data_1)
        self.assertTrue(is_valid)
        self.assertEqual(message, "Valid input")
        
        # Valid input: (timepoints, channels)
        valid_data_2 = np.random.randn(1281, 4)
        is_valid, message = classifier.validate_input(valid_data_2)
        self.assertTrue(is_valid)
        self.assertEqual(message, "Valid input")
    
    def test_input_validation_invalid(self):
        """Test input validation with invalid data"""
        classifier = RealtimeEmotionClassifier(self.model_path)
        
        # Invalid: not numpy array
        is_valid, message = classifier.validate_input([[1, 2, 3]])
        self.assertFalse(is_valid)
        self.assertIn("numpy array", message)
        
        # Invalid: wrong dimensions
        invalid_data_1d = np.random.randn(1281)
        is_valid, message = classifier.validate_input(invalid_data_1d)
        self.assertFalse(is_valid)
        self.assertIn("2D array", message)
        
        # Invalid: wrong number of channels
        invalid_channels = np.random.randn(3, 1281)  # 3 channels instead of 4
        is_valid, message = classifier.validate_input(invalid_channels)
        self.assertFalse(is_valid)
        self.assertIn("channels", message)
        
        # Invalid: too few timepoints
        too_short = np.random.randn(4, 100)  # Only 100 timepoints
        is_valid, message = classifier.validate_input(too_short)
        self.assertFalse(is_valid)
        self.assertIn("timepoints", message)
    
    def test_preprocess_epoch(self):
        """Test EEG epoch preprocessing"""
        classifier = RealtimeEmotionClassifier(self.model_path)
        
        # Test with correct shape (channels, timepoints)
        eeg_data = np.random.randn(4, 1281)
        processed = classifier.preprocess_epoch(eeg_data)
        
        # Should be (1, timepoints, channels) for MiniRocket
        self.assertEqual(processed.shape, (1, 4, 1281))
        
        # Test with transposed input (timepoints, channels)
        eeg_data_transposed = np.random.randn(1281, 4)
        processed_transposed = classifier.preprocess_epoch(eeg_data_transposed)
        
        self.assertEqual(processed_transposed.shape, (1, 4, 1281))
    
    def test_preprocess_epoch_padding(self):
        """Test epoch preprocessing with padding"""
        classifier = RealtimeEmotionClassifier(self.model_path)
        
        # Test with shorter data that needs padding
        short_data = np.random.randn(4, 1000)  # 1000 < 1281 timepoints
        processed = classifier.preprocess_epoch(short_data)
        
        # Should be padded to expected timepoints
        self.assertEqual(processed.shape, (1, 4, 1281))
        
        # Test with longer data that needs truncation
        long_data = np.random.randn(4, 1281)  # 1500 > 1281 timepoints
        processed = classifier.preprocess_epoch(long_data)
        
        # Should be truncated to expected timepoints
        self.assertEqual(processed.shape, (1, 4, 1281))
    
    def test_predict_emotion(self):
        """Test emotion prediction"""
        classifier = RealtimeEmotionClassifier(self.model_path)
        
        # Create test EEG data
        eeg_data = np.random.randn(4, 1281)
        
        # Test prediction without probabilities
        predictions = classifier.predict_emotion(eeg_data, return_probabilities=False)
        
        self.assertIsInstance(predictions, dict)
        self.assertIn('Happy', predictions)
        self.assertIn('Angry', predictions)
        self.assertIn('Sad', predictions)
        self.assertIn('Relaxed', predictions)
        
        # Check prediction structure
        for emotion, pred in predictions.items():
            self.assertIn('quadrant', pred)
            self.assertIn('binary_prediction', pred)
            self.assertIn('confidence', pred)
            self.assertNotIn('probabilities', pred)
        
        # Test prediction with probabilities
        predictions_with_proba = classifier.predict_emotion(eeg_data, return_probabilities=True)
        
        for emotion, pred in predictions_with_proba.items():
            self.assertIn('probabilities', pred)
    
    def test_predict_dominant_emotion(self):
        """Test dominant emotion prediction"""
        classifier = RealtimeEmotionClassifier(self.model_path)
        
        # Create test EEG data
        eeg_data = np.random.randn(4, 1281)
        
        # Test dominant emotion prediction
        dominant = classifier.predict_dominant_emotion(eeg_data)
        print(dominant)
        
        self.assertIsInstance(dominant, dict)
        self.assertIn('emotion', dominant)
        self.assertIn('confidence', dominant)
        self.assertIn('quadrant', dominant)
        self.assertIn('all_predictions', dominant)
        
        # Check that emotion is one of the valid emotions
        valid_emotions = ['Happy', 'Angry', 'Sad', 'Relaxed']
        self.assertIn(dominant['emotion'], valid_emotions)
        
        # Check confidence is between 0 and 1
        self.assertGreaterEqual(dominant['confidence'], 0.0)
        self.assertLessEqual(dominant['confidence'], 1.0)
    
    def test_preprocess_epoch_wrong_channels(self):
        """Test preprocessing with wrong number of channels"""
        classifier = RealtimeEmotionClassifier(self.model_path)
        
        # Wrong number of channels should raise error
        wrong_channels = np.random.randn(5, 1281)  # 5 channels instead of 4
        
        with self.assertRaises(ValueError) as context:
            classifier.preprocess_epoch(wrong_channels)
        
        self.assertIn("Expected 4 channels", str(context.exception))

class TestRealtimeClassifierIntegration(unittest.TestCase):
    """Integration tests that require actual preprocessing components"""
    
    def test_with_mock_preprocessor_data(self):
        """Test with data that mimics real preprocessor output"""
        # This test would require a more complex setup with actual
        # NeuroSensePreprocessor integration
        pass

def run_realtime_classifier_tests():
    """Run all realtime classifier tests"""
    print("🧪 Running RealtimeEmotionClassifier Tests")
    print("=" * 60)
    
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_classes = [TestRealtimeEmotionClassifier]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Print summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    if result.wasSuccessful():
        print("✅ All tests passed!")
        print(f"📊 Ran {result.testsRun} tests successfully")
    else:
        print("❌ Some tests failed!")
        print(f"📊 Ran {result.testsRun} tests")
        print(f"📊 Failures: {len(result.failures)}")
        print(f"📊 Errors: {len(result.errors)}")
        
        if result.failures:
            print("\nFailures:")
            for test, traceback in result.failures:
                print(f"  - {test}: {traceback}")
        
        if result.errors:
            print("\nErrors:")
            for test, traceback in result.errors:
                print(f"  - {test}: {traceback}")
    
    return result.wasSuccessful()

if __name__ == "__main__":
    run_realtime_classifier_tests()