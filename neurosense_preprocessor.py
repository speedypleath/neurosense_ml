import numpy as np
import mne
from sklearn.neighbors import LocalOutlierFactor
from meegkit.detrend import reduce_ringing
import pickle
import os
import pandas as pd
import warnings
import time
warnings.filterwarnings('ignore')


def remove_artifacts(signal, sr=256):
    # Process the entire signal but ensure it's at least 63 seconds
    n_channels, n_samples = signal.shape
    required_samples = int(62 * sr)  # 62 seconds worth of samples
    
    if n_samples < required_samples:
        # Return None for files shorter than 62 seconds
        # This will cause an error in MNE, which will be caught
        return None
    
    # Process the signal in segments: baseline (0-3s) and stimulus (3s-end)
    baseline_end = int(3 * sr)
    
    # Clean the baseline period (0-3s)
    baseline_data = signal[:, 0:baseline_end]
    baseline_clean = np.zeros_like(baseline_data)
    
    for ch in range(n_channels):
        x = baseline_data[ch, :].reshape(-1, 1)
        lof = LocalOutlierFactor(n_neighbors=20, contamination=0.1)
        labels = lof.fit_predict(x)
        mask = labels == -1
        y = reduce_ringing(x.T, mask.astype(int))
        baseline_clean[ch, :] = y.T.ravel()[:baseline_data.shape[1]]
    
    # Clean the stimulus period (3s-end)
    stim_data = signal[:, baseline_end:]
    stim_clean = np.zeros_like(stim_data)
    
    for ch in range(n_channels):
        x = stim_data[ch, :].reshape(-1, 1)
        lof = LocalOutlierFactor(n_neighbors=20, contamination=0.1)
        labels = lof.fit_predict(x)
        mask = labels == -1
        y = reduce_ringing(x.T, mask.astype(int))
        stim_clean[ch, :] = y.T.ravel()[:stim_data.shape[1]]
    
    # Return the same shape as input by concatenating cleaned segments
    return np.concatenate([baseline_clean, stim_clean], axis=1)

class NeuroSensePreprocessor:
    """
    EEG preprocessing pipeline for NeuroSense dataset following the paper methodology
    """
    
    def __init__(self, csv_path, sampling_rate=256, filter_low=1, filter_high=45):
        self.sampling_rate = sampling_rate
        self.filter_low = filter_low
        self.filter_high = filter_high
        self.channel_names = ['AF7', 'AF8', 'TP9', 'TP10']
        self.csv_path = csv_path

    def get_subject_list(self):
        """
        Get list of unique subjects from CSV
            
        Returns:
        list: List of unique subject IDs
        """
        import pandas as pd
        df = pd.read_csv(self.csv_path)
        return sorted(df['subject_id'].unique().tolist())
    
    def get_trial_list(self, subject_id=None):
        """
        Get list of trials, optionally filtered by subject
        
        Parameters:
        subject_id: str, optional
            Filter by specific subject ID
            
        Returns:
        list: List of trial dictionaries with metadata
        """
        df = pd.read_csv(self.csv_path)
        if subject_id:
            df = df[df['subject_id'] == subject_id]
        return df[['subject_id', 'trial_id', 'valence', 'arousal', 'file_path']].to_dict('records')
    
    def create_epochs_structure(self, raw_data, events, event_id, tmin=-0.5, tmax=5.0):
        """
        Create EEG epochs structure using MNE framework
        """
        info = mne.create_info(
            ch_names=self.channel_names,
            sfreq=self.sampling_rate,
            ch_types='eeg',
            verbose=False
        )
        
        raw = mne.io.RawArray(raw_data.T, info, verbose=False)
        
        epochs = mne.Epochs(
            raw, events, event_id,
            tmin=tmin, tmax=tmax,
            baseline=(0., 5.),
            preload=True,
            verbose=False,
            reject=None,  # Disable automatic rejection
            flat=None     # Disable flat channel detection
        )
        
        return epochs

    def create_subepochs(self, epochs, subepoch_length=5.0):
        """
        Divide processed EEG data into 5-second sub-epochs
        """
        data = epochs.get_data()
        sfreq = epochs.info['sfreq']
        
        samples_per_subepoch = int(subepoch_length * sfreq)
        
        subepochs_data = []
        subepochs_labels = []
        
        for epoch_idx, epoch_data in enumerate(data):
            if epoch_data.shape[1] < samples_per_subepoch:
                continue
                
            n_subepochs = epoch_data.shape[1] // samples_per_subepoch
            
            for sub_idx in range(n_subepochs):
                start_sample = sub_idx * samples_per_subepoch
                end_sample = start_sample + samples_per_subepoch
                
                subepoch = epoch_data[:, start_sample:end_sample]
                subepochs_data.append(subepoch)
                subepochs_labels.append(epochs.events[epoch_idx, 2])
        
        return np.array(subepochs_data), np.array(subepochs_labels)

    def load_subject_data(self, subject_id):
        """
        Load data for a single subject
        
        Parameters:
        subject_id: str
            Subject ID to load
            
        Returns:
        dict: Subject data
        """        

        
        
        # Initialize storage for this subject
        all_eeg_data = []
        all_events = []
        all_baseline_events = []
        all_subject_ids = []
        all_valence = []
        all_arousal = []
        
        current_sample = 0
        trials = self.get_trial_list(subject_id)
        print(f"Loading {len(trials)} trials for subject {subject_id}...")
        for trial in trials:
            try:
                eeg_data = self.process_trial(trial)

                if eeg_data is None:
                    continue
                
                all_eeg_data.append(eeg_data)
                
                # Create events
                baseline_start = current_sample
                stimulus_start = current_sample + 3 * self.sampling_rate
                
                all_baseline_events.append([baseline_start, 0, 1])
                all_events.append([stimulus_start, 0, 2])
                
                # Store metadata
                all_subject_ids.append(trial['subject_id'])
                all_valence.append(trial['valence'])
                all_arousal.append(trial['arousal'])
                
                current_sample += eeg_data.shape[0]
            
            except Exception as e:
                print(f"Error loading {trial['file_path']}: {e}")
                continue
        
        if not all_eeg_data:
            raise ValueError(f"No valid data loaded for subject {subject_id}")
        
        # Combine data for this subject
        combined_eeg = np.concatenate(all_eeg_data, axis=0)
        events_array = np.array(all_events)
        baseline_events_array = np.array(all_baseline_events)
        
        print(f"Subject {subject_id} loaded:")
        print(f"  - Total samples: {combined_eeg.shape[0]}")
        print(f"  - Trials: {len(all_events)}")
        
        return {
            'eeg_data': combined_eeg,
            'events': events_array,
            'baseline_events': baseline_events_array,
            'subject_ids': np.array(all_subject_ids),
            'valence_scores': np.array(all_valence),
            'arousal_scores': np.array(all_arousal),
            'event_id': {'stimulus': 1}
        }

    def process_trial(self, trial_info):
        """
        Process a single trial through the complete pipeline
        
        Parameters:
        trial_info: dict
            Trial information dictionary from CSV
            
        Returns:
        dict: Processed trial data
        """
        try:
            subject_id = trial_info['subject_id']
            trial_id = trial_info['trial_id']
            
            print(f"Processing {subject_id}/{trial_id}...")
            
            path = trial_info['file_path']         
            raw = mne.io.read_raw_edf(path, preload=True)

            # === Band-pass 1–45 Hz ===
            raw.filter(1., 45., fir_design="firwin", verbose=False)

            # Check duration before artifact removal
            duration = raw.n_times / raw.info['sfreq']
            if duration < 62.0:
                print(f"   Skipping {subject_id}/{trial_id}: {duration:.1f}s < 62s required")
                return None

            raw.apply_function(remove_artifacts, channel_wise=False)

            eeg_data = raw.get_data().T  # Transpose to (samples, channels)
            eeg_data *= 1e6  # Convert to microvolts
            
            return eeg_data
            
        except Exception as e:
            import traceback
            print(f"Error processing trial {trial_info.get('trial_id', 'unknown')}: {str(e)}")
            traceback.print_exc()
            return None

    def load_dataset(self):
        """
        Load NeuroSense dataset optimized for machine learning
        
        Returns:
        dict: Dataset containing processed data ready for ML
            {'X': features, 'y_valence': labels, 'y_arousal': labels, 'subject_ids': ids}
        """
        print("📊 Loading NeuroSense dataset for machine learning...")
        
        subjects = self.get_subject_list()
        print(f"   Processing {len(subjects)} subjects...")
        
        # ML-ready format
        all_features = []
        all_valence = []
        all_arousal = []
        all_subject_ids = []
        successful_subjects = 0
        total_trials = 0
        
        for i, subject_id in enumerate(subjects, 1):
            print(f"   [{i}/{len(subjects)}] Processing {subject_id}...")
            try:
                subject_data = self.load_subject_data(subject_id)
                
                if subject_data and 'eeg_data' in subject_data:
                    # Process EEG data into sub-epochs for ML
                    eeg_data = subject_data['eeg_data']
                    events = subject_data['events']
                    
                    # Create epochs
                    epochs = self.create_epochs_structure(
                        eeg_data, events, {'stimulus': 1}, 
                        tmin=0.0, tmax=5.0
                    )
                    
                    # Create sub-epochs (5-second windows)
                    subepochs_data, subepochs_labels = self.create_subepochs(epochs, subepoch_length=5.0)
                    
                    if subepochs_data is not None and len(subepochs_data) > 0:
                        # Flatten sub-epochs for ML (samples, features)
                        n_subepochs = subepochs_data.shape[0]
                        features = subepochs_data.reshape(n_subepochs, -1)  # Flatten each sub-epoch
                        
                        # Get corresponding valence/arousal labels
                        valence_scores = subject_data['valence_scores']
                        arousal_scores = subject_data['arousal_scores']
                        
                        # Repeat labels for each sub-epoch of each trial
                        for trial_idx in range(len(valence_scores)):
                            # Find sub-epochs for this trial
                            trial_start = trial_idx * (n_subepochs // len(valence_scores))
                            trial_end = (trial_idx + 1) * (n_subepochs // len(valence_scores))
                            
                            if trial_end <= n_subepochs:
                                trial_features = features[trial_start:trial_end]
                                n_trial_subepochs = trial_features.shape[0]
                                
                                all_features.append(trial_features)
                                all_valence.extend([valence_scores[trial_idx]] * n_trial_subepochs)
                                all_arousal.extend([arousal_scores[trial_idx]] * n_trial_subepochs)
                                all_subject_ids.extend([subject_id] * n_trial_subepochs)
                                total_trials += 1
                        
                        successful_subjects += 1
                        print(f"      ✅ {subject_id}: {len(valence_scores)} trials, {n_subepochs} sub-epochs")
                    else:
                        print(f"      ⚠️  {subject_id}: No sub-epochs generated")
                else:
                    print(f"      ❌ {subject_id}: No EEG data loaded")
                    
            except Exception as e:
                print(f"      ❌ {subject_id}: Error - {str(e)[:50]}...")
                import traceback
                traceback.print_exc()
        
        if all_features:
            # Combine all features
            X = np.vstack(all_features)
            y_valence = np.array(all_valence)
            y_arousal = np.array(all_arousal)
            subject_ids = np.array(all_subject_ids)
            
            print(f"\n📊 ML Dataset Ready:")
            print(f"   ✅ Subjects: {successful_subjects}/{len(subjects)}")
            print(f"   ✅ Total trials: {total_trials}")
            print(f"   ✅ Features shape: {X.shape}")
            print(f"   ✅ Valence range: [{y_valence.min():.2f}, {y_valence.max():.2f}]")
            print(f"   ✅ Arousal range: [{y_arousal.min():.2f}, {y_arousal.max():.2f}]")
            
            return {
                'X': X,
                'y_valence': y_valence,
                'y_arousal': y_arousal,
                'subject_ids': subject_ids,
                'n_subjects': successful_subjects,
                'n_trials': total_trials,
                'feature_shape': X.shape[1]
            }
        else:
            print("\n❌ No data loaded successfully")
            return None