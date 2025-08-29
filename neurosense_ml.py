import numpy as np
import scipy.stats
from sklearn.model_selection import LeaveOneGroupOut, RandomizedSearchCV
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from eeg_feature_extraction import calc_feature_vector
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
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

    def create_valence_labels(self, valence_scores):
        # Use extreme quartile-based approach for maximum separation
        # Low valence: bottom 20%, High valence: top 20% (excludes middle 60%)
        q20 = np.percentile(valence_scores, 20)
        q80 = np.percentile(valence_scores, 80)
        
        # Create binary labels: exclude middle values for clearer separation
        low_valence_mask = valence_scores <= q20
        high_valence_mask = valence_scores >= q80
        
        # Only keep samples with clear low or high valence
        valid_mask = low_valence_mask | high_valence_mask
        labels = high_valence_mask[valid_mask].astype(int)
        
        print(f"    Valence thresholds: Low≤{q20:.3f}, High≥{q80:.3f}")
        print(f"    Samples: {np.sum(low_valence_mask)} low, {np.sum(high_valence_mask)} high, {np.sum(~valid_mask)} excluded")
        
        return labels, valid_mask
    
    def create_arousal_labels(self, arousal_scores):
        # Use extreme quartile-based approach for maximum separation
        # Low arousal: bottom 20%, High arousal: top 20% (excludes middle 60%)
        q20 = np.percentile(arousal_scores, 20)
        q80 = np.percentile(arousal_scores, 80)
        
        # Create binary labels: exclude middle values for clearer separation
        low_arousal_mask = arousal_scores <= q20
        high_arousal_mask = arousal_scores >= q80
        
        # Only keep samples with clear low or high arousal
        valid_mask = low_arousal_mask | high_arousal_mask
        labels = high_arousal_mask[valid_mask].astype(int)
        
        print(f"    Arousal thresholds: Low≤{q20:.3f}, High≥{q80:.3f}")
        print(f"    Samples: {np.sum(low_arousal_mask)} low, {np.sum(high_arousal_mask)} high, {np.sum(~valid_mask)} excluded")
        
        return labels, valid_mask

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
    
    def extract_features_from_epochs(self, X):
        """
        Extract features from epoched EEG data using traditional feature extraction
        
        Parameters:
        X: numpy array of shape (n_epochs, n_channels, n_timepoints)
        
        Returns:
        feature_matrix: numpy array of shape (n_epochs, n_features)
        """
        feature_vectors = []
        
        for epoch_idx in range(X.shape[0]):
            # Get single epoch: (n_channels, n_timepoints)
            epoch = X[epoch_idx]
            
            # Transpose to (n_timepoints, n_channels) for calc_feature_vector
            epoch_transposed = epoch.T
            
            # Extract features (state=None means no label)
            features, feature_names = calc_feature_vector(epoch_transposed, state=None)
            feature_vectors.append(features)
        
        return np.array(feature_vectors), feature_names

    def plot_confusion_matrix(self, y_true, y_pred, labels, title="Confusion Matrix", save_path=None):
        """
        Plot confusion matrix with nice formatting
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels,
                   square=True, cbar_kws={'shrink': 0.8})
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  📊 Confusion matrix saved: {save_path}")
        else:
            plt.show()
        
        plt.close()
        
        # Return confusion matrix for storage
        return cm

    def create_ml_pipeline(self, classifier_type='xgb'):
        """
        Create ML pipeline with traditional feature extraction + classifier
        """
        params = {
            'max_depth': 6, 
            'n_estimators': 100,
            'colsample_bylevel': 0.5,
            'colsample_bytree': 0.6,
            'learning_rate': 0.2,
            'random_state': 20,
            'alpha': 10,
            'lambda': 8
        }
        
        # Choose classifier
        if classifier_type == 'svm':
            classifier = SVC(
                kernel='rbf',
                probability=True,
                class_weight='balanced',
                random_state=self.random_state
            )
        elif classifier_type == 'linear_svm':
            classifier = SVC(
                kernel='linear',
                probability=True,
                class_weight='balanced',
                random_state=self.random_state
            )
        elif classifier_type == 'ridge':
            classifier = RidgeClassifier(
                class_weight='balanced',
                random_state=self.random_state
            )
        elif classifier_type == 'logistic':
            classifier = LogisticRegression(
                class_weight='balanced',
                random_state=self.random_state,
                max_iter=1000
            )
        elif classifier_type == 'rf':
            classifier = RandomForestClassifier(
                class_weight='balanced',
                random_state=self.random_state,
                n_jobs=-1
            )
        elif classifier_type == 'xgb':
            classifier = xgb.XGBClassifier(**params)
        else:
            raise ValueError(f"Unknown classifier_type: {classifier_type}")
            
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', classifier)
        ])
        
        return pipeline
    
    def define_hyperparameter_grid(self):
        """
        Define hyperparameter grid for optimization
        """
        param_grid = {
            'minirocket__num_kernels': [1000, 5000],
            'minirocket__max_dilations_per_kernel': [32],
            'scaler': [StandardScaler(), MinMaxScaler(), RobustScaler()],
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
            pipeline = self.create_ml_pipeline(n_features=10000)  # Reduced features
            param_grid = self.define_hyperparameter_grid()
            
            # Faster hyperparameter optimization
            search = RandomizedSearchCV(
                pipeline,
                param_grid,
                cv=2,  # Reduced CV folds
                scoring='accuracy',
                n_iter=20,  # Reduced iterations for speed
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
    
    def fast_validation_with_features(self, X_features, y, subject_ids, quadrant_name="unknown", n_splits=5):
        """
        Fast validation using extracted features with confusion matrix generation
        """
        from sklearn.model_selection import GroupShuffleSplit
        
        unique_subjects = np.unique(subject_ids)
        
        results = {
            'test_scores': [],
            'train_scores': [],
            'subject_predictions': {},
            'subject_probabilities': {},
            'best_params_per_fold': [],
            'confusion_matrices': [],
            'y_true_all': [],
            'y_pred_all': []
        }
        
        print(f"    Fast validation for {quadrant_name} ({n_splits} splits from {len(unique_subjects)} subjects)...")
        
        # Use GroupShuffleSplit for faster validation
        gss = GroupShuffleSplit(n_splits=n_splits, test_size=0.2, random_state=self.random_state)
        
        for fold_idx, (train_idx, test_idx) in enumerate(gss.split(X_features, y, subject_ids)):
            test_subjects = np.unique(subject_ids[test_idx])
            print(f"      Fold {fold_idx + 1}/{n_splits}: Testing {len(test_subjects)} subjects")
            
            X_train, X_test = X_features[train_idx], X_features[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Create pipeline with XGBoost
            pipeline = self.create_ml_pipeline(classifier_type='xgb')
            
            # Fit and predict
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            
            # Calculate scores
            test_score = accuracy_score(y_test, y_pred)
            train_score = pipeline.score(X_train, y_train)
            
            results['test_scores'].append(test_score)
            results['train_scores'].append(train_score)
            results['best_params_per_fold'].append({})
            
            # Store all predictions for final confusion matrix
            results['y_true_all'].extend(y_test.tolist())
            results['y_pred_all'].extend(y_pred.tolist())
            
            # Generate confusion matrix for this fold
            cm = confusion_matrix(y_test, y_pred)
            results['confusion_matrices'].append(cm)
            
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
            
            print(f"        Split {fold_idx + 1}: {test_score:.3f}")
        
        # Generate final confusion matrix from all predictions  
        quadrant_labels = ['Not ' + quadrant_name.split('_')[1], quadrant_name.split('_')[1]]
        final_cm = self.plot_confusion_matrix(
            results['y_true_all'], 
            results['y_pred_all'],
            labels=quadrant_labels,
            title=f'{quadrant_name} - Overall Confusion Matrix',
            save_path=f'./confusion_matrix_{quadrant_name.lower()}.png'
        )
        results['final_confusion_matrix'] = final_cm
        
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
    
    def train_valence_model(self, X, subject_ids, valence_scores, arousal_scores=None):
        """
        Train binary classification model for valence (high vs low)
        Uses both valence and arousal info like Russell's quadrants
        """
        print("\nTraining Valence Binary Model")
        
        if arousal_scores is not None:
            # Create binary labels using both valence and arousal (like successful quadrant approach)
            valence_median = np.median(valence_scores)
            arousal_median = np.median(arousal_scores)
            
            # High valence: both high-valence quadrants (Happy + Relaxed)
            # Low valence: both low-valence quadrants (Angry + Sad)
            high_valence_mask = valence_scores >= valence_median
            low_valence_mask = valence_scores < valence_median
            
            binary_labels = high_valence_mask.astype(int)
            valid_mask = np.ones(len(binary_labels), dtype=bool)  # Use all samples
            
            print(f"    Using median-split approach like successful quadrants")
            print(f"    Valence threshold: {valence_median:.3f}")
        else:
            # Fallback to original filtering approach
            binary_labels, valid_mask = self.create_valence_labels(valence_scores)
        
        # Filter data to only include clear high/low valence samples
        X_filtered = X[valid_mask]
        subject_ids_filtered = subject_ids[valid_mask]
        
        # Check class balance
        pos_samples = np.sum(binary_labels)
        neg_samples = len(binary_labels) - pos_samples
        print(f"  Class balance: {pos_samples} high valence, {neg_samples} low valence")
        
        if pos_samples < 5 or neg_samples < 5:
            print(f"  Skipping valence model - insufficient samples")
            return
        
        # Extract features first
        print(f"  Extracting features from {len(binary_labels)} epochs...")
        X_features, feature_names = self.extract_features_from_epochs(X_filtered)
        print(f"  Extracted {X_features.shape[1]} features per epoch")
        
        classifier = 'xgb'
        
        print(f"  Using {classifier} for final model training...")
        from sklearn.model_selection import GroupKFold
        
        results = {
            'test_scores': [],
            'train_scores': [],
            'best_params_per_fold': [],
            'confusion_matrices': [],
            'y_true_all': [],
            'y_pred_all': []
        }
        
        # Use cross-validation with extracted features
        gss = GroupKFold(n_splits=5)
        
        for fold_idx, (train_idx, test_idx) in enumerate(gss.split(X_features, binary_labels, subject_ids_filtered)):
            print(f"    Fold {fold_idx + 1}/5")
            
            X_train, X_test = X_features[train_idx], X_features[test_idx]
            y_train, y_test = binary_labels[train_idx], binary_labels[test_idx]
            print(len(y_train))

            # Create pipeline with best classifier
            pipeline = self.create_ml_pipeline(classifier_type=classifier)
            param_grid = self.define_hyperparameter_grid()
            
            # Faster hyperparameter optimization
            search = RandomizedSearchCV(
                pipeline,
                param_grid,
                cv=2,  # Reduced CV folds
                scoring='accuracy',
                n_iter=20,  # Reduced iterations for speed
                random_state=self.random_state,
                n_jobs=-1
            )

            # Fit and predict
            search.fit(X_train, y_train)
            y_pred = search.predict(X_test)
            
            # Calculate scores
            test_score = accuracy_score(y_test, y_pred)
            train_score = search.score(X_train, y_train)
            
            results['test_scores'].append(test_score)
            results['train_scores'].append(train_score)
            results['best_params_per_fold'].append({})
            
            # Store all predictions for final confusion matrix
            results['y_true_all'].extend(y_test.tolist())
            results['y_pred_all'].extend(y_pred.tolist())
            
            # Generate confusion matrix for this fold
            cm = confusion_matrix(y_test, y_pred)
            results['confusion_matrices'].append(cm)
            
            print(f"      Fold {fold_idx + 1}: {test_score:.3f}")
        
    def train_arousal_model(self, X, subject_ids, arousal_scores, valence_scores=None):
        """
        Train binary classification model for arousal (high vs low)
        Uses both valence and arousal info like Russell's quadrants
        """
        print("\nTraining Arousal Binary Model")
        
        if valence_scores is not None:
            # Create binary labels using both valence and arousal (like successful quadrant approach)
            valence_median = np.median(valence_scores)
            arousal_median = np.median(arousal_scores)
            
            # High arousal: both high-arousal quadrants (Happy + Angry)
            # Low arousal: both low-arousal quadrants (Sad + Relaxed)
            high_arousal_mask = arousal_scores >= arousal_median
            low_arousal_mask = arousal_scores < arousal_median
            
            binary_labels = high_arousal_mask.astype(int)
            valid_mask = np.ones(len(binary_labels), dtype=bool)  # Use all samples
            
            print(f"    Using median-split approach like successful quadrants")
            print(f"    Arousal threshold: {arousal_median:.3f}")
        else:
            # Fallback to original filtering approach
            binary_labels, valid_mask = self.create_arousal_labels(arousal_scores)
        
        # Filter data to only include clear high/low arousal samples
        X_filtered = X[valid_mask]
        subject_ids_filtered = subject_ids[valid_mask]
        
        # Check class balance
        pos_samples = np.sum(binary_labels)
        neg_samples = len(binary_labels) - pos_samples
        print(f"  Class balance: {pos_samples} high arousal, {neg_samples} low arousal")
        
        if pos_samples < 5 or neg_samples < 5:
            print(f"  Skipping arousal model - insufficient samples")
            return
        
        # Test different classifiers first
        classifier_results, best_classifier = self.test_binary_classifiers(
            X_filtered, binary_labels, subject_ids_filtered, "Arousal"
        )
        
        # Use best classifier for final training
        best_clf_type = {
            'XGB': 'xgb'
        }[best_classifier]
        
        print(f"  Using {best_classifier} for final model training...")
        from sklearn.model_selection import GroupShuffleSplit
        
        results = {
            'test_scores': [],
            'train_scores': [],
            'best_params_per_fold': [],
            'confusion_matrices': [],
            'y_true_all': [],
            'y_pred_all': []
        }
        
        # Use more thorough validation for binary models
        gss = GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=self.random_state)
        
        # Extract features first  
        print(f"  Extracting features from {len(binary_labels)} epochs...")
        X_features, feature_names = self.extract_features_from_epochs(X_filtered)
        print(f"  Extracted {X_features.shape[1]} features per epoch")
        
        for fold_idx, (train_idx, test_idx) in enumerate(gss.split(X_features, binary_labels)):
            print(f"    Fold {fold_idx + 1}/5")
            
            X_train, X_test = X_features[train_idx], X_features[test_idx]
            y_train, y_test = binary_labels[train_idx], binary_labels[test_idx]
            
            # Create pipeline with best classifier
            pipeline = self.create_ml_pipeline(classifier_type=best_clf_type)
            
            # Simple training
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            
            test_score = accuracy_score(y_test, y_pred)
            train_score = pipeline.score(X_train, y_train)
            
            results['test_scores'].append(test_score)
            results['train_scores'].append(train_score)
            results['best_params_per_fold'].append({})
            
            # Store all predictions for final confusion matrix
            results['y_true_all'].extend(y_test.tolist())
            results['y_pred_all'].extend(y_pred.tolist())
            
            # Generate confusion matrix for this fold
            cm = confusion_matrix(y_test, y_pred)
            results['confusion_matrices'].append(cm)
            
            print(f"      Fold {fold_idx + 1}: {test_score:.3f}")
        
        # Train final model on all data using best classifier
        print(f"  Training final arousal model on all data...")
        
        final_pipeline = self.create_ml_pipeline(classifier_type=best_clf_type)
        final_pipeline.fit(X_features, binary_labels)
        
        # Generate final confusion matrix from all CV predictions
        final_cm = self.plot_confusion_matrix(
            results['y_true_all'], 
            results['y_pred_all'],
            labels=['Low Arousal', 'High Arousal'],
            title='Arousal Binary Classification - Overall Confusion Matrix',
            save_path='./confusion_matrix_arousal.png'
        )
        results['final_confusion_matrix'] = final_cm
        
        # Store results and final model
        results['final_model'] = final_pipeline
        results['feature_extractor'] = {
            'X_raw': X_filtered,
            'feature_names': feature_names
        }
        self.results['arousal'] = results
        self.models['arousal'] = final_pipeline
        
        mean_acc = np.mean(results['test_scores'])
        std_acc = np.std(results['test_scores'])
        print(f"  Validation Accuracy: {mean_acc:.3f} ± {std_acc:.3f}")
        print(f"  Final model trained on all {len(binary_labels)} samples")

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
            
            # Extract features first
            print(f"    Extracting features from {len(binary_labels)} epochs...")
            X_features, feature_names = self.extract_features_from_epochs(X)
            print(f"    Extracted {X_features.shape[1]} features per epoch")
            
            # Fast validation with extracted features
            results = self.fast_validation_with_features(X_features, binary_labels, subject_ids, 
                                                        f"Quadrant_{quadrant}", n_splits=3)
            
            # Train final model on all data using XGBoost
            print(f"    Training final model on all data...")
            
            final_pipeline = self.create_ml_pipeline(classifier_type='xgb')
            final_pipeline.fit(X_features, binary_labels)
            
            # Store results and final model
            results['final_model'] = final_pipeline
            self.results[f'quadrant_{quadrant}'] = results
            self.models[f'quadrant_{quadrant}'] = final_pipeline  # Store for easy access
            
            mean_acc = np.mean(results['test_scores'])
            std_acc = np.std(results['test_scores'])
            print(f"  Validation Accuracy: {mean_acc:.3f} ± {std_acc:.3f}")
            print(f"  Final model trained on all {len(binary_labels)} samples")
    
    def train_all_models(self, X, subject_ids, valence_scores, arousal_scores):
        """
        Train all emotion recognition models: valence, arousal, and quadrant models
        """
        print("\n🤖 Training All Emotion Recognition Models")
        print("=" * 60)
        
        # Train binary valence model (using both valence and arousal like quadrants)
        self.train_valence_model(X, subject_ids, valence_scores, arousal_scores)
        
        # Train binary arousal model (using both valence and arousal like quadrants)
        self.train_arousal_model(X, subject_ids, arousal_scores, valence_scores)
        
        # Train quadrant models
        print("\n🏋️  Training Russell's Quadrant Models...")
        self.train_quadrant_models(X, subject_ids, valence_scores, arousal_scores)
     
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
            
            # Print confusion matrix summary if available
            if 'final_confusion_matrix' in results:
                cm = results['final_confusion_matrix']
                print(f"  Confusion Matrix:")
                print(f"    TN: {cm[0,0]}, FP: {cm[0,1]}")
                print(f"    FN: {cm[1,0]}, TP: {cm[1,1]}")
                
                # Calculate precision, recall, F1
                if cm[1,1] + cm[0,1] > 0:  # Avoid division by zero
                    precision = cm[1,1] / (cm[1,1] + cm[0,1])
                    print(f"  Precision: {precision:.3f}")
                
                if cm[1,1] + cm[1,0] > 0:  # Avoid division by zero
                    recall = cm[1,1] / (cm[1,1] + cm[1,0])
                    print(f"  Recall: {recall:.3f}")
                    
                if 'precision' in locals() and 'recall' in locals() and precision + recall > 0:
                    f1 = 2 * (precision * recall) / (precision + recall)
                    print(f"  F1-Score: {f1:.3f}")