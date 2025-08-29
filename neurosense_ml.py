import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, RandomizedSearchCV
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.metrics import accuracy_score
from sktime.transformations.panel.rocket import MiniRocket
import warnings
warnings.filterwarnings('ignore')

class NeuroSenseMLModel:
    """
    Machine Learning model for NeuroSense emotion recognition using MiniRocket + SVM
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.best_params = {}
        self.results = {}
        
    def create_russell_quadrant_labels(self, valence_scores, arousal_scores):
        """
        Convert valence and arousal scores to Russell's quadrant labels
        1: High valence, High arousal (Happy)
        2: Low valence, High arousal (Angry) 
        3: Low valence, Low arousal (Sad)
        4: High valence, Low arousal (Relaxed)
        """
        labels = np.zeros(len(valence_scores))
        
        valence_median = np.median(valence_scores)
        arousal_median = np.median(arousal_scores)
        
        for i, (v, a) in enumerate(zip(valence_scores, arousal_scores)):
            if v >= valence_median and a >= arousal_median:
                labels[i] = 1  # Happy
            elif v < valence_median and a >= arousal_median:
                labels[i] = 2  # Angry
            elif v < valence_median and a < arousal_median:
                labels[i] = 3  # Sad
            else:
                labels[i] = 4  # Relaxed
                
        return labels.astype(int)
    
    def create_binary_labels(self, quadrant_labels, target_quadrant):
        """
        Create binary labels for one-vs-all classification
        """
        return (quadrant_labels == target_quadrant).astype(int)
    
    def create_ml_pipeline(self, n_features=10000, max_dilations_per_kernel=32):
        """
        Create ML pipeline with MiniRocket + SVM
        """
        pipeline = Pipeline([
            ('minirocket', MiniRocket(
                num_kernels=n_features,
                max_dilations_per_kernel=max_dilations_per_kernel,
                random_state=self.random_state
            )),
            ('scaler', StandardScaler()),
            ('classifier', SVC(
                kernel='rbf',
                probability=True,
                random_state=self.random_state
            ))
        ])
        
        return pipeline
    
    def define_hyperparameter_grid(self):
        """
        Define hyperparameter grid for optimization
        """
        param_grid = {
            'minirocket__num_kernels': [1000, 5000, 10000],
            'minirocket__max_dilations_per_kernel': [16, 32, 64],
            'scaler': [StandardScaler(), MinMaxScaler(), RobustScaler()],
            'classifier__C': [0.1, 1.0, 10.0, 100.0],
            'classifier__gamma': ['scale', 'auto', 0.001, 0.01, 0.1]
        }
        
        return param_grid
    
    def fast_validation(self, X, y, subject_ids, quadrant_name="unknown", n_splits=5):
        """
        Fast validation using random subject splits instead of full LOSO
        """
        from sklearn.model_selection import GroupShuffleSplit
        
        unique_subjects = np.unique(subject_ids)
        
        results = {
            'test_scores': [],
            'train_scores': [],
            'subject_predictions': {},
            'subject_probabilities': {},
            'best_params_per_fold': []
        }
        
        print(f"Fast validation for {quadrant_name} ({n_splits} splits from {len(unique_subjects)} subjects)...")
        
        # Use GroupShuffleSplit for faster validation
        gss = GroupShuffleSplit(n_splits=n_splits, test_size=0.2, random_state=self.random_state)
        
        for fold_idx, (train_idx, test_idx) in enumerate(gss.split(X, y, subject_ids)):
            test_subjects = np.unique(subject_ids[test_idx])
            print(f"  Fold {fold_idx + 1}/{n_splits}: Testing {len(test_subjects)} subjects")
            
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Create pipeline with reduced hyperparameter search for speed
            pipeline = self.create_ml_pipeline(n_features=2000)  # Reduced features
            param_grid = self.define_fast_hyperparameter_grid()
            
            # Faster hyperparameter optimization
            search = RandomizedSearchCV(
                pipeline,
                param_grid,
                cv=2,  # Reduced CV folds
                scoring='accuracy',
                n_iter=5,  # Reduced iterations for speed
                random_state=self.random_state,
                n_jobs=-1
            )
            
            # Fit and predict
            search.fit(X_train, y_train)
            y_pred = search.predict(X_test)
            y_proba = search.predict_proba(X_test)[:, 1] if search.predict_proba(X_test).shape[1] > 1 else search.predict_proba(X_test).flatten()
            
            # Calculate scores
            test_score = accuracy_score(y_test, y_pred)
            train_score = search.score(X_train, y_train)
            
            results['test_scores'].append(test_score)
            results['train_scores'].append(train_score)
            results['best_params_per_fold'].append(search.best_params_)
            
            # Store predictions by test subjects
            for subject in test_subjects:
                subject_mask = subject_ids[test_idx] == subject
                if subject_mask.any():
                    subject_test_idx = np.where(subject_mask)[0]
                    results['subject_predictions'][subject] = {
                        'true': y_test[subject_test_idx],
                        'predicted': y_pred[subject_test_idx],
                        'accuracy': accuracy_score(y_test[subject_test_idx], y_pred[subject_test_idx])
                    }
            
            print(f"    Split {fold_idx + 1}: {test_score:.3f}")
        
        return results
    
    def define_fast_hyperparameter_grid(self):
        """
        Define a smaller hyperparameter grid for faster training
        """
        param_grid = {
            'minirocket__num_kernels': [1000, 2000],  # Reduced options
            'classifier__C': [1.0, 10.0],  # Reduced options
            'classifier__gamma': ['scale', 0.01]  # Reduced options
        }
        
        return param_grid
    
    def train_quadrant_models(self, X, subject_ids, valence_scores, arousal_scores):
        """
        Train models for all four Russell's quadrants
        """
        # Convert to quadrant labels
        quadrant_labels = self.create_russell_quadrant_labels(valence_scores, arousal_scores)
        
        print("Quadrant distribution:")
        unique, counts = np.unique(quadrant_labels, return_counts=True)
        for q, c in zip(unique, counts):
            print(f"  Quadrant {q}: {c} samples")
        
        # Train binary classifiers for each quadrant
        quadrant_names = {1: "Happy", 2: "Angry", 3: "Sad", 4: "Relaxed"}
        
        for quadrant in [1, 2, 3, 4]:
            print(f"\nTraining Quadrant {quadrant} ({quadrant_names[quadrant]}) Model")
            
            # Create binary labels
            binary_labels = self.create_binary_labels(quadrant_labels, quadrant)
            
            # Check class balance
            pos_samples = np.sum(binary_labels)
            neg_samples = len(binary_labels) - pos_samples
            print(f"  Class balance: {pos_samples} positive, {neg_samples} negative")
            
            if pos_samples < 5 or neg_samples < 5:
                print(f"  Skipping quadrant {quadrant} - insufficient samples")
                continue
            
            # Fast validation instead of full LOSO
            results = self.fast_validation(X, binary_labels, subject_ids, 
                                         f"Quadrant_{quadrant}", n_splits=3)
            
            # Train final model on all data using best hyperparameters
            print(f"  Training final model on all data...")
            best_params = results['best_params_per_fold'][0]  # Use first fold's best params
            
            final_pipeline = self.create_ml_pipeline(n_features=2000)
            final_pipeline.set_params(**best_params)
            final_pipeline.fit(X, binary_labels)
            
            # Store results and final model
            results['final_model'] = final_pipeline
            self.results[f'quadrant_{quadrant}'] = results
            self.models[f'quadrant_{quadrant}'] = final_pipeline  # Store for easy access
            
            mean_acc = np.mean(results['test_scores'])
            std_acc = np.std(results['test_scores'])
            print(f"  Validation Accuracy: {mean_acc:.3f} ± {std_acc:.3f}")
            print(f"  Final model trained on all {len(binary_labels)} samples")
     
    def generate_classification_report(self):
        """
        Generate comprehensive classification report
        """
        report = {}
        
        for model_name, results in self.results.items():
            if not results['test_scores']:
                continue
                
            report[model_name] = {
                'mean_accuracy': np.mean(results['test_scores']),
                'std_accuracy': np.std(results['test_scores']),
                'accuracy_range': [np.min(results['test_scores']), np.max(results['test_scores'])],
                'n_subjects': len(results['subject_predictions'])
            }
        
        return report
    
    def print_results_summary(self):
        """
        Print comprehensive results summary
        """
        print("\n" + "="*60)
        print("NEUROSENSE EMOTION RECOGNITION RESULTS")
        print("="*60)
        
        for model_name, results in self.results.items():
            if not results['test_scores']:
                continue
                
            print(f"\n{model_name.upper().replace('_', ' ')}:")
            mean_acc = np.mean(results['test_scores'])
            std_acc = np.std(results['test_scores'])
            min_acc = np.min(results['test_scores'])
            max_acc = np.max(results['test_scores'])
            
            print(f"  Mean Accuracy: {mean_acc:.3f} ± {std_acc:.3f}")
            print(f"  Range: [{min_acc:.3f}, {max_acc:.3f}]")
            print(f"  Subjects: {len(results['subject_predictions'])}")


def run_neurosense_ml_analysis(dataset, segment_length=10.0):
    """
    Run complete NeuroSense ML analysis
    """
    print("="*60)
    print("NEUROSENSE ML ANALYSIS")
    print("="*60)
    
    ml_model = NeuroSenseMLModel(random_state=42)
    for trial in dataset:
        X_baseline = trial["baseline_data"]
        X_stimulus = trial["stimulus_data"]
        
        # Extend subject metadata to match processed samples
        n_processed = X_stimulus.shape[0]
        n_original = len(dataset['subject_ids'])
        
        if n_processed != n_original:
            # Calculate how many sub-epochs per trial
            sub_epochs_per_trial = n_processed // n_original
            print(f"Sub-epochs per trial: {sub_epochs_per_trial}")
            
            # Extend metadata
            extended_subject_ids = np.repeat(dataset['subject_ids'], sub_epochs_per_trial)
            extended_valence = np.repeat(dataset['valence_scores'], sub_epochs_per_trial)
            extended_arousal = np.repeat(dataset['arousal_scores'], sub_epochs_per_trial)
            
            # Trim to exact match
            extended_subject_ids = extended_subject_ids[:n_processed]
            extended_valence = extended_valence[:n_processed]
            extended_arousal = extended_arousal[:n_processed]
        else:
            extended_subject_ids = dataset['subject_ids']
            extended_valence = dataset['valence_scores']
            extended_arousal = dataset['arousal_scores']
        
    print(f"Final data shapes: X={X_stimulus.shape}, subjects={len(extended_subject_ids)}")
    
    # Train emotion recognition models
    print("\nTraining Russell's Quadrant Models...")
    ml_model.train_quadrant_models(
        X_stimulus,
        extended_subject_ids,
        extended_valence,
        extended_arousal
    )

    # Generate results
    print("\nGenerating Results...")
    report = ml_model.generate_classification_report()
    ml_model.print_results_summary()
    
    return {
        'ml_model': ml_model,
        'results': ml_model.results,
        'report': report,
    }