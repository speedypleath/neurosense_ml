#!/usr/bin/env python3
"""
Test the load_subject_data function from neurosense_preprocessor
"""

import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neurosense_preprocessor import NeuroSensePreprocessor

def test_load_subject_data():
    """Test the load_subject_data function"""
    print("🧪 Testing load_subject_data Function")
    print("=" * 50)
    
    # Initialize preprocessor
    preprocessor = NeuroSensePreprocessor("./entries.csv")
    
    if not Path().exists():
        print("❌ entries.csv not found. Cannot test load_subject_data.")
        return
    
    try:
        # Test 1: Get list of available subjects
        print("📋 Getting list of subjects...")
        subjects = preprocessor.get_subject_list()
        print(f"   ✅ Found {len(subjects)} subjects: {subjects[:5]}{'...' if len(subjects) > 5 else ''}")
        
        if len(subjects) == 0:
            print("❌ No subjects found in CSV")
            return
        
        # Test 2: Load data for first subject
        test_subject = subjects[0]
        print(f"\n🔍 Testing load_subject_data with subject: {test_subject}")
        
        subject_data = preprocessor.load_subject_data(test_subject)
        
        print(f"   ✅ Successfully loaded subject {test_subject}")
        print(f"   📊 Data structure type: {type(subject_data)}")
        
        if isinstance(subject_data, dict):
            print(f"   📊 Keys in subject_data: {list(subject_data.keys())}")
            
            # Check required keys
            required_keys = ['eeg_data', 'events', 'event_id', 'baseline_events']
            for key in required_keys:
                if key in subject_data:
                    print(f"   ✅ Has required key '{key}': {type(subject_data[key])}")
                    if hasattr(subject_data[key], 'shape'):
                        print(f"      Shape: {subject_data[key].shape}")
                else:
                    print(f"   ⚠️  Missing key '{key}'")
        
        # Test 3: Load data for a few more subjects
        print(f"\n🔍 Testing with multiple subjects...")
        test_subjects = subjects[:3]  # Test first 3 subjects
        
        for i, subject_id in enumerate(test_subjects, 1):
            print(f"   [{i}/3] Loading {subject_id}...")
            try:
                data = preprocessor.load_subject_data(subject_id)
                if isinstance(data, dict) and 'eeg_data' in data:
                    print(f"      ✅ {subject_id}: EEG shape {data['eeg_data'].shape}")
                else:
                    print(f"      ⚠️  {subject_id}: Unexpected data structure")
            except Exception as e:
                print(f"      ❌ {subject_id}: Error - {str(e)[:50]}...")
        
        # Test 4: Test with non-existent subject
        print(f"\n🔍 Testing error handling with non-existent subject...")
        try:
            fake_data = preprocessor.load_subject_data("FAKE_SUBJECT_999")
            print("   ⚠️  Unexpected success with fake subject")
        except Exception as e:
            print(f"   ✅ Error handling works: {str(e)}")
        
    except Exception as e:
        print(f"❌ Testing error: {str(e)}")
        import traceback
        traceback.print_exc()

def test_subject_data_structure():
    """Test the structure and content of loaded subject data"""
    print("\n📊 Analyzing Subject Data Structure")
    print("=" * 50)
    
    csv_path = "./entries.csv"
    preprocessor = NeuroSensePreprocessor(csv_path)
    
    if not Path(csv_path).exists():
        print("❌ entries.csv not found.")
        return
    
    try:
        subjects = preprocessor.get_subject_list()
        if len(subjects) == 0:
            print("❌ No subjects found")
            return
        
        test_subject = subjects[0]
        print(f"🔍 Analyzing data structure for subject: {test_subject}")
        
        subject_data = preprocessor.load_subject_data(test_subject)
        
        def analyze_data_item(name, data):
            """Helper function to analyze data items"""
            print(f"   📊 {name}:")
            print(f"      Type: {type(data)}")
            if hasattr(data, 'shape'):
                print(f"      Shape: {data.shape}")
                print(f"      Dtype: {data.dtype}")
                if len(data.shape) > 0 and data.shape[0] > 0:
                    print(f"      Range: [{data.min():.3f}, {data.max():.3f}]")
            elif isinstance(data, (list, tuple)):
                print(f"      Length: {len(data)}")
                if len(data) > 0:
                    print(f"      First item: {data[0]}")
            elif isinstance(data, dict):
                print(f"      Keys: {list(data.keys())}")
            else:
                print(f"      Value: {data}")
        
        if isinstance(subject_data, dict):
            for key, value in subject_data.items():
                analyze_data_item(key, value)
        else:
            analyze_data_item("subject_data", subject_data)
            
    except Exception as e:
        print(f"❌ Analysis error: {str(e)}")

if __name__ == "__main__":
    print("🧪 load_subject_data Function Test")
    print("=" * 60)
    print("Testing the load_subject_data function from NeuroSensePreprocessor")
    print("=" * 60)
    
    # Test 1: Basic functionality
    test_load_subject_data()
    
    # Test 2: Data structure analysis
    test_subject_data_structure()
    
    print("\n" + "=" * 60)
    print("📋 TEST SUMMARY")
    print("=" * 60)
    
    print("✅ Tests completed for load_subject_data function")
    print("📊 This function should:")
    print("   • Load trial data for a specific subject from CSV")
    print("   • Return structured data with EEG data and events")
    print("   • Handle errors gracefully for missing subjects")
    print("   • Combine multiple trials for the subject if applicable")