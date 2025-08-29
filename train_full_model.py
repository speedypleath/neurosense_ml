#!/usr/bin/env python3
"""
Main script to train NeuroSense emotion recognition models on the full dataset
and save them for real-time application integration.
"""

import numpy as np
import pickle
import os
from pathlib import Path
import time
from datetime import datetime

from neurosense_preprocessor import NeuroSensePreprocessor
from neurosense_ml import NeuroSenseMLModel

def load_full_dataset(csv_path="./entries.csv", max_subjects=None, cache_path="./processed_dataset.pkl"):
    """
    Load the complete NeuroSense dataset with proper epoching
    
    Parameters:
    csv_path: str - Path to the CSV file
    max_subjects: int - Maximum number of subjects to process (for testing)
    cache_path: str - Path to cache the processed dataset
    
    Returns:
    dict: Complete dataset with all subjects
    """
    print("🚀 Loading Full NeuroSense Dataset")
    print("=" * 60)
    
    # Check if cache exists
    if Path(cache_path).exists():
        print(f"📦 Found cached dataset at {cache_path}")
        try:
            with open(cache_path, 'rb') as f:
                dataset = pickle.load(f)
            
            print(f"✅ Loaded cached dataset: {dataset['X'].shape[0]} epochs from {len(np.unique(dataset['subject_ids']))} subjects")
            
            # Filter by max_subjects if needed
            if max_subjects is not None:
                unique_subjects = np.unique(dataset['subject_ids'])[:max_subjects]
                mask = np.isin(dataset['subject_ids'], unique_subjects)
                
                dataset = {
                    'X': dataset['X'][mask],
                    'valence_scores': dataset['valence_scores'][mask],
                    'arousal_scores': dataset['arousal_scores'][mask],
                    'subject_ids': dataset['subject_ids'][mask],
                    'preprocessing_info': dataset['preprocessing_info']
                }
                print(f"📊 Filtered to {max_subjects} subjects: {dataset['X'].shape[0]} epochs")
            
            return dataset
            
        except Exception as e:
            print(f"❌ Error loading cache: {e}")
            print("🔄 Processing from scratch...")
    
    print("🔄 Processing dataset from scratch...")
    preprocessor = NeuroSensePreprocessor(csv_path)
    
    # Get all subjects
    subjects = preprocessor.get_subject_list()
    if max_subjects:
        subjects = subjects[:max_subjects]
        print(f"📊 Processing {len(subjects)} subjects (limited for testing)")
    else:
        print(f"📊 Processing all {len(subjects)} subjects")
    
    # Initialize data storage
    all_epochs = []
    all_valence = []
    all_arousal = []
    all_subject_ids = []
    successful_subjects = 0
    
    start_time = time.time()
    
    for i, subject_id in enumerate(subjects, 1):
        print(f"\n[{i}/{len(subjects)}] Processing subject {subject_id}...")
        
        try:
            # Load subject data (this takes time due to EEG processing)
            subject_data = preprocessor.load_subject_data(subject_id)
            
            # Create proper epochs for this subject
            epochs = preprocessor.create_epochs_structure(
                raw_data=subject_data['eeg_data'],  # (samples, channels)
                events=subject_data['events'],
                event_id={'stimulus': 2},
            )
            
            # Extract epoch data
            epoch_data = epochs.get_data()  # (n_epochs, n_channels, n_timepoints)
            n_epochs = epoch_data.shape[0]
            
            print(f"   ✅ {subject_id}: {n_epochs} epochs, shape {epoch_data.shape}")
            
            # Store data
            all_epochs.append(epoch_data)
            all_valence.extend(subject_data['valence_scores'][:n_epochs])
            all_arousal.extend(subject_data['arousal_scores'][:n_epochs])
            all_subject_ids.extend([subject_id] * n_epochs)
            
            successful_subjects += 1
            
        except Exception as e:
            print(f"   ❌ {subject_id}: Error - {str(e)}")
            continue
    
    if successful_subjects == 0:
        raise ValueError("No subjects processed successfully!")
    
    # Combine all data
    print(f"\n📊 Combining data from {successful_subjects} subjects...")
    X = np.concatenate(all_epochs, axis=0)  # (total_epochs, channels, timepoints)
    y_valence = np.array(all_valence)
    y_arousal = np.array(all_arousal)
    subject_ids = np.array(all_subject_ids)
    
    elapsed_time = time.time() - start_time
    print(f"⏱️  Dataset loading completed in {elapsed_time/60:.1f} minutes")
    print(f"📊 Final dataset shape: {X.shape} ({X.shape[0]} epochs)")
    print(f"📊 Subjects: {len(np.unique(subject_ids))} unique subjects")
    print(f"📊 Valence range: [{y_valence.min():.2f}, {y_valence.max():.2f}]")
    print(f"📊 Arousal range: [{y_arousal.min():.2f}, {y_arousal.max():.2f}]")
    
    dataset = {
        'X': X,
        'valence_scores': y_valence,
        'arousal_scores': y_arousal,
        'subject_ids': subject_ids,
        'preprocessing_info': {
            'sampling_rate': 256,
            'channels': ['AF7', 'AF8', 'TP9', 'TP10'],
            'epoch_length': 5.0,
            'timepoints': X.shape[2],
            'filter_range': [1, 45]
        }
    }
    
    # Save processed dataset to cache
    print(f"💾 Saving processed dataset to {cache_path}")
    try:
        with open(cache_path, 'wb') as f:
            pickle.dump(dataset, f)
        print(f"✅ Dataset cached successfully")
    except Exception as e:
        print(f"⚠️ Warning: Could not save cache: {e}")
    
    return dataset

def train_models(dataset):
    """
    Train emotion recognition models on the full dataset
    
    Parameters:
    dataset: dict - Complete dataset from load_full_dataset()
    
    Returns:
    NeuroSenseMLModel: Trained model with all quadrant classifiers
    """
    print("\n🤖 Training Emotion Recognition Models")
    print("=" * 60)
    
    # Initialize ML model
    ml_model = NeuroSenseMLModel(random_state=42)
    
    # Data is in correct format for MiniRocket (epochs, channels, timepoints)
    X = dataset['X']
    print(f"📊 Data shape: {X.shape} (epochs, channels, timepoints)")
    
    # Train all models: valence, arousal, and quadrant models
    ml_model.train_all_models(
        X=dataset['X'],  # Use original format for the training method
        subject_ids=dataset['subject_ids'],
        valence_scores=dataset['valence_scores'],
        arousal_scores=dataset['arousal_scores']
    )
    
    # Print results summary
    ml_model.print_results_summary()
    
    return ml_model

def save_models_for_deployment(ml_model, dataset, output_dir="./models"):
    """
    Save trained models and metadata for real-time application
    
    Parameters:
    ml_model: NeuroSenseMLModel - Trained model
    dataset: dict - Dataset with preprocessing info
    output_dir: str - Directory to save models
    """
    print(f"\n💾 Saving Models for Real-time Deployment")
    print("=" * 60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Create model package
    model_package = {
        'timestamp': datetime.now().isoformat(),
        'ml_model': ml_model,
        'preprocessing_info': dataset['preprocessing_info'],
        'training_summary': {
            'total_epochs': len(dataset['subject_ids']),
            'unique_subjects': len(np.unique(dataset['subject_ids'])),
            'valence_range': [dataset['valence_scores'].min(), dataset['valence_scores'].max()],
            'arousal_range': [dataset['arousal_scores'].min(), dataset['arousal_scores'].max()]
        },
        'model_performance': ml_model.generate_classification_report()
    }
    
    # Save complete model package
    model_path = os.path.join(output_dir, 'neurosense_emotion_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model_package, f)
    print(f"✅ Complete model saved: {model_path}")
    
    # Save individual models separately for easier access
    if 'valence' in ml_model.models:
        valence_path = os.path.join(output_dir, 'valence_model.pkl')
        with open(valence_path, 'wb') as f:
            pickle.dump({
                'model': ml_model.models['valence'],
                'results': ml_model.results['valence'],
                'preprocessing_info': dataset['preprocessing_info'],
                'timestamp': datetime.now().isoformat()
            }, f)
        print(f"✅ Valence model saved: {valence_path}")
    
    if 'arousal' in ml_model.models:
        arousal_path = os.path.join(output_dir, 'arousal_model.pkl')
        with open(arousal_path, 'wb') as f:
            pickle.dump({
                'model': ml_model.models['arousal'],
                'results': ml_model.results['arousal'],
                'preprocessing_info': dataset['preprocessing_info'],
                'timestamp': datetime.now().isoformat()
            }, f)
        print(f"✅ Arousal model saved: {arousal_path}")
    
    # Save quadrant models as a group
    quadrant_models = {k: v for k, v in ml_model.models.items() if k.startswith('quadrant_')}
    if quadrant_models:
        quadrant_path = os.path.join(output_dir, 'quadrant_models.pkl')
        with open(quadrant_path, 'wb') as f:
                     pickle.dump({
                         'models': quadrant_models,
                         'results': {k: v for k, v in ml_model.results.items() if k.startswith('quadrant_')},
                         'preprocessing_info': dataset['preprocessing_info'],
                         'timestamp': datetime.now().isoformat()
                     }, f)
        print(f"✅ Quadrant models saved: {quadrant_path}")
    
    # Save model performance report as text
    report_path = os.path.join(output_dir, 'model_performance.txt')
    with open(report_path, 'w') as f:
        f.write("NEUROSENSE EMOTION RECOGNITION MODEL PERFORMANCE\\n")
        f.write("="*60 + "\\n\\n")
        f.write(f"Training Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\\n")
        f.write(f"Total Epochs: {model_package['training_summary']['total_epochs']}\\n")
        f.write(f"Unique Subjects: {model_package['training_summary']['unique_subjects']}\\n\\n")
        
        for model_name, performance in model_package['model_performance'].items():
            f.write(f"{model_name.upper()}:\\n")
            f.write(f"  Mean Accuracy: {performance['mean_accuracy']:.3f}\\n")
            f.write(f"  Std Accuracy: {performance['std_accuracy']:.3f}\\n")
            f.write(f"  Accuracy Range: {performance['accuracy_range']}\\n")
            f.write(f"  Subjects: {performance['n_subjects']}\\n\\n")
    
    print(f"✅ Performance report saved: {report_path}")
    
    return model_path

def main():
    """
    Main function to run the complete training pipeline
    """
    print("🧪 NeuroSense Emotion Recognition - Full Training Pipeline")
    print("=" * 70)
    
    # Check if CSV file exists
    csv_path = "./entries.csv"
    if not Path(csv_path).exists():
        print(f"❌ Dataset file not found: {csv_path}")
        print("   Please ensure the entries.csv file is in the current directory")
        return
    
    try:
        # Step 1: Load full dataset
        print("\\n🔄 STEP 1: Loading Complete Dataset")
        dataset = load_full_dataset(csv_path)
        
        # Step 2: Train models
        print("\\n🔄 STEP 2: Training Models")
        trained_model = train_models(dataset)
        
        # Step 3: Save for deployment
        print("\\n🔄 STEP 3: Saving for Deployment")
        model_path = save_models_for_deployment(trained_model, dataset)
        
        # Final summary
        print("\\n🎉 TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print(f"📁 Trained model saved at: {model_path}")
        print("🚀 Ready for real-time application integration!")
        
        # Quick verification
        print("\\n📋 Quick Model Verification:")
        with open(model_path, 'rb') as f:
            loaded_model = pickle.load(f)
        print(f"✅ Model can be loaded successfully")
        print(f"📊 Performance summary: {len(loaded_model['model_performance'])} quadrant models trained")
        
    except Exception as e:
        print(f"❌ Training pipeline failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()