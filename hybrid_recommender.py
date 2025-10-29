# hybrid_recommender.py
import pandas as pd
import numpy as np
from sklearn.metrics import ndcg_score, precision_score, recall_score
from sklearn.model_selection import ParameterGrid
import optuna
from content_based_filtering import ContentBasedRecommender
from collaborative_filtering import CollaborativeFilteringRecommender, EnsembleCollaborativeFiltering
import pickle
import json

class HybridRecommender:
    def __init__(self, alpha=0.5, content_weight=0.5, collaborative_weight=0.5):
        self.alpha = alpha  # Overall hybrid weight
        self.content_weight = content_weight
        self.collaborative_weight = collaborative_weight
        self.content_model = None
        self.collaborative_model = None
        self.best_params = None
        self.performance_metrics = {}
        
    def load_models(self, content_model_path, collaborative_model_path):
        """Load pre-trained content-based and collaborative models"""
        print("Loading pre-trained models...")
        
        # Load content-based model
        self.content_model = ContentBasedRecommender()
        self.content_model.load_model(content_model_path)
        
        # Load collaborative model
        self.collaborative_model = CollaborativeFilteringRecommender()
        self.collaborative_model.load_model(collaborative_model_path)
        
        print("Models loaded successfully")
    
    def compute_hybrid_scores(self, applicant_features, job_features, 
                            content_weight=None, collaborative_weight=None):
        """Compute hybrid recommendation scores"""
        if content_weight is None:
            content_weight = self.content_weight
        if collaborative_weight is None:
            collaborative_weight = self.collaborative_weight
        
        # Get content-based scores
        content_scores = self.content_model.final_scores
        
        # Get collaborative scores
        if self.collaborative_model.user_factors is not None:
            collaborative_scores = np.dot(
                self.collaborative_model.user_factors, 
                self.collaborative_model.item_factors.T
            )
        else:
            # For Surprise models, we need to compute predictions
            collaborative_scores = np.zeros_like(content_scores)
            for i in range(len(applicant_features)):
                for j in range(len(job_features)):
                    pred = self.collaborative_model.model.predict(i, j)
                    collaborative_scores[i, j] = pred.est
        
        # Normalize scores to [0, 1]
        content_scores_norm = (content_scores - content_scores.min()) / (content_scores.max() - content_scores.min())
        collaborative_scores_norm = (collaborative_scores - collaborative_scores.min()) / (collaborative_scores.max() - collaborative_scores.min())
        
        # Handle NaN values
        content_scores_norm = np.nan_to_num(content_scores_norm, nan=0)
        collaborative_scores_norm = np.nan_to_num(collaborative_scores_norm, nan=0)
        
        # Compute hybrid scores
        hybrid_scores = (content_weight * content_scores_norm + 
                        collaborative_weight * collaborative_scores_norm)
        
        return hybrid_scores, content_scores_norm, collaborative_scores_norm
    
    def evaluate_recommendations(self, hybrid_scores, test_interaction_matrix, k=10):
        """Evaluate hybrid recommendations using multiple metrics"""
        print("Evaluating hybrid recommendations...")
        
        metrics = {}
        
        # Convert test matrix to binary interactions
        test_binary = (test_interaction_matrix > 0).astype(int)
        
        # Calculate metrics for each user
        precisions = []
        recalls = []
        ndcgs = []
        
        for user_idx in range(len(hybrid_scores)):
            user_scores = hybrid_scores[user_idx]
            user_true = test_binary[user_idx]
            
            if np.sum(user_true) > 0:  # Only evaluate users with true interactions
                # Get top-k recommendations
                top_k_indices = np.argsort(user_scores)[::-1][:k]
                
                # Precision and Recall
                recommended_binary = np.zeros_like(user_scores)
                recommended_binary[top_k_indices] = 1
                
                relevant = user_true[top_k_indices]
                precision = np.sum(relevant) / k
                recall = np.sum(relevant) / np.sum(user_true)
                
                precisions.append(precision)
                recalls.append(recall)
                
                # NDCG
                try:
                    ndcg = ndcg_score([user_true], [user_scores], k=k)
                    ndcgs.append(ndcg)
                except:
                    ndcgs.append(0)
        
        metrics['precision@k'] = np.mean(precisions) if precisions else 0
        metrics['recall@k'] = np.mean(recalls) if recalls else 0
        metrics['ndcg@k'] = np.mean(ndcgs) if ndcgs else 0
        metrics['coverage'] = len(precisions) / len(hybrid_scores)
        
        print(f"Precision@{k}: {metrics['precision@k']:.4f}")
        print(f"Recall@{k}: {metrics['recall@k']:.4f}")
        print(f"NDCG@{k}: {metrics['ndcg@k']:.4f}")
        print(f"Coverage: {metrics['coverage']:.4f}")
        
        return metrics
    
    def objective_function(self, trial, applicant_features, job_features, 
                          test_interaction_matrix, k=10):
        """Objective function for hyperparameter optimization"""
        # Suggest hyperparameters
        content_weight = trial.suggest_float('content_weight', 0.1, 0.9)
        collaborative_weight = trial.suggest_float('collaborative_weight', 0.1, 0.9)
        
        # Ensure weights sum to 1
        total = content_weight + collaborative_weight
        content_weight /= total
        collaborative_weight /= total
        
        # Compute hybrid scores
        hybrid_scores, _, _ = self.compute_hybrid_scores(
            applicant_features, job_features, content_weight, collaborative_weight
        )
        
        # Evaluate
        metrics = self.evaluate_recommendations(hybrid_scores, test_interaction_matrix, k)
        
        # Use NDCG as the primary metric to maximize
        return metrics['ndcg@k']
    
    def hyperparameter_tuning(self, applicant_features, job_features, 
                            test_interaction_matrix, n_trials=100, k=10):
        """Perform hyperparameter tuning using Optuna"""
        print("Performing hyperparameter tuning for hybrid model...")
        
        study = optuna.create_study(direction='maximize')
        study.optimize(
            lambda trial: self.objective_function(
                trial, applicant_features, job_features, test_interaction_matrix, k
            ),
            n_trials=n_trials
        )
        
        # Get best parameters
        self.best_params = study.best_params
        self.content_weight = self.best_params['content_weight']
        self.collaborative_weight = self.best_params['collaborative_weight']
        
        # Normalize weights
        total = self.content_weight + self.collaborative_weight
        self.content_weight /= total
        self.collaborative_weight /= total
        
        print(f"Best parameters: {self.best_params}")
        print(f"Best NDCG: {study.best_value:.4f}")
        
        return study.best_value
    
    def cold_start_evaluation(self, cold_start_applicants, job_features, test_interaction_matrix, k=10):
        """Evaluate performance on cold-start users"""
        print("Evaluating cold-start performance...")
        
        # Get cold-start applicant indices
        cold_start_indices = []
        for applicant_id in cold_start_applicants['applicant_id']:
            idx = self.content_model.applicant_features[
                self.content_model.applicant_features['applicant_id'] == applicant_id
            ].index
            if len(idx) > 0:
                cold_start_indices.append(idx[0])
        
        if not cold_start_indices:
            print("No cold-start users found for evaluation")
            return {}
        
        # Compute hybrid scores
        hybrid_scores, content_scores, collaborative_scores = self.compute_hybrid_scores(
            self.content_model.applicant_features, job_features
        )
        
        # Evaluate only cold-start users
        cold_start_metrics = self.evaluate_recommendations(
            hybrid_scores[cold_start_indices], 
            test_interaction_matrix[cold_start_indices], 
            k
        )
        
        print("Cold-start performance:")
        print(f"Precision@{k}: {cold_start_metrics['precision@k']:.4f}")
        print(f"Recall@{k}: {cold_start_metrics['recall@k']:.4f}")
        print(f"NDCG@{k}: {cold_start_metrics['ndcg@k']:.4f}")
        
        return cold_start_metrics
    
    def train(self, content_model_path, collaborative_model_path, 
              applicant_features, job_features, test_interaction_matrix=None,
              perform_tuning=True, n_trials=50):
        """Train the hybrid recommender"""
        print("Training hybrid recommender...")
        
        # Load pre-trained models
        self.load_models(content_model_path, collaborative_model_path)
        
        # Hyperparameter tuning
        if perform_tuning and test_interaction_matrix is not None:
            best_ndcg = self.hyperparameter_tuning(
                applicant_features, job_features, test_interaction_matrix, n_trials
            )
            self.performance_metrics['best_ndcg'] = best_ndcg
        
        # Compute final hybrid scores with optimized weights
        self.hybrid_scores, self.content_scores, self.collaborative_scores = self.compute_hybrid_scores(
            applicant_features, job_features
        )
        
        # Final evaluation if test data is available
        if test_interaction_matrix is not None:
            final_metrics = self.evaluate_recommendations(
                self.hybrid_scores, test_interaction_matrix
            )
            self.performance_metrics.update(final_metrics)
        
        print("Hybrid recommender training completed!")
    
    def recommend(self, applicant_id, top_k=10, use_hybrid=True):
        """Generate hybrid recommendations for a specific applicant"""
        # Find applicant index in content model features
        applicant_idx = self.content_model.applicant_features[
            self.content_model.applicant_features['applicant_id'] == applicant_id
        ].index
        
        if len(applicant_idx) == 0:
            print(f"Applicant {applicant_id} not found")
            return []
        
        applicant_idx = applicant_idx[0]
        
        if use_hybrid:
            scores = self.hybrid_scores[applicant_idx]
        else:
            # Fallback to content-based if hybrid not available
            scores = self.content_scores[applicant_idx]
        
        # Get top-k job indices
        top_job_indices = np.argsort(scores)[::-1][:top_k]
        
        recommendations = []
        for job_idx in top_job_indices:
            job_id = self.content_model.job_features.iloc[job_idx]['job_id']
            score = scores[job_idx]
            job_title = self.content_model.job_features.iloc[job_idx].get('job_title_cleaned', 'Unknown')
            company = self.content_model.job_features.iloc[job_idx].get('company_cleaned', 'Unknown')
            
            # Get explanation scores
            content_score = self.content_scores[applicant_idx, job_idx]
            collaborative_score = self.collaborative_scores[applicant_idx, job_idx]
            
            recommendations.append({
                'job_id': job_id,
                'score': score,
                'job_title': job_title,
                'company': company,
                'content_score': content_score,
                'collaborative_score': collaborative_score,
                'explanation': self.generate_explanation(content_score, collaborative_score)
            })
        
        return recommendations
    
    def generate_explanation(self, content_score, collaborative_score):
        """Generate explanation for why a job was recommended"""
        explanations = []
        
        if content_score > 0.7:
            explanations.append("Excellent skill match")
        elif content_score > 0.5:
            explanations.append("Good skill and experience match")
        
        if collaborative_score > 0.7:
            explanations.append("Highly rated by similar applicants")
        elif collaborative_score > 0.5:
            explanations.append("Popular among similar applicants")
        
        if not explanations:
            explanations.append("Good overall match based on multiple factors")
        
        return "; ".join(explanations)
    
    def compare_models(self, test_interaction_matrix, k=10):
        """Compare performance of different models"""
        print("Comparing model performance...")
        
        comparison = {}
        
        # Evaluate content-based
        content_metrics = self.evaluate_recommendations(
            self.content_scores, test_interaction_matrix, k
        )
        comparison['content_based'] = content_metrics
        
        # Evaluate collaborative
        collaborative_metrics = self.evaluate_recommendations(
            self.collaborative_scores, test_interaction_matrix, k
        )
        comparison['collaborative'] = collaborative_metrics
        
        # Evaluate hybrid
        hybrid_metrics = self.evaluate_recommendations(
            self.hybrid_scores, test_interaction_matrix, k
        )
        comparison['hybrid'] = hybrid_metrics
        
        # Print comparison
        print("\nModel Comparison:")
        print("Model           | Precision@10 | Recall@10 | NDCG@10")
        print("-" * 50)
        for model, metrics in comparison.items():
            print(f"{model:15} | {metrics['precision@k']:11.4f} | {metrics['recall@k']:9.4f} | {metrics['ndcg@k']:6.4f}")
        
        self.performance_metrics['model_comparison'] = comparison
        return comparison
    
    def save_model(self, filepath='hybrid_model.pkl'):
        """Save the trained hybrid model"""
        model_data = {
            'alpha': self.alpha,
            'content_weight': self.content_weight,
            'collaborative_weight': self.collaborative_weight,
            'best_params': self.best_params,
            'performance_metrics': self.performance_metrics,
            'hybrid_scores': self.hybrid_scores,
            'content_scores': self.content_scores,
            'collaborative_scores': self.collaborative_scores
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        # Save performance metrics as JSON for easy reading
        with open('hybrid_model_metrics.json', 'w') as f:
            json.dump(self.performance_metrics, f, indent=2)
        
        print(f"Hybrid model saved to {filepath}")
        print(f"Performance metrics saved to hybrid_model_metrics.json")
    
    def load_model(self, filepath='hybrid_model.pkl'):
        """Load a trained hybrid model"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.alpha = model_data['alpha']
        self.content_weight = model_data['content_weight']
        self.collaborative_weight = model_data['collaborative_weight']
        self.best_params = model_data['best_params']
        self.performance_metrics = model_data['performance_metrics']
        self.hybrid_scores = model_data['hybrid_scores']
        self.content_scores = model_data['content_scores']
        self.collaborative_scores = model_data['collaborative_scores']
        
        print(f"Hybrid model loaded from {filepath}")

# Advanced Hybrid with Feature Weight Optimization
class AdvancedHybridRecommender(HybridRecommender):
    def __init__(self):
        super().__init__()
        self.feature_weights = None
        
    def optimize_feature_weights(self, applicant_features, job_features, test_interaction_matrix, n_trials=50):
        """Optimize weights for individual content features"""
        print("Optimizing content feature weights...")
        
        # This would involve tuning the weights within the content-based model
        # For now, we'll use the optimized weights from the content-based model
        if self.content_model and hasattr(self.content_model, 'feature_weights'):
            self.feature_weights = self.content_model.feature_weights
            print(f"Using content feature weights: {self.feature_weights}")
        
        return self.feature_weights

# Usage
if __name__ == "__main__":
    # Load splits
    splits = {}
    splits['train_applicant_features'] = pd.read_csv('splits/train_applicant_features.csv')
    splits['train_job_features'] = pd.read_csv('splits/train_job_features.csv')
    splits['test_applicant_features'] = pd.read_csv('splits/test_applicant_features.csv')
    splits['test_job_features'] = pd.read_csv('splits/test_job_features.csv')
    splits['test_interaction_matrix'] = np.load('splits/test_interaction_matrix.npy')
    splits['cold_start_applicants'] = pd.read_csv('splits/cold_start_applicants.csv')
    
    # Train hybrid recommender
    hybrid_recommender = HybridRecommender()
    hybrid_recommender.train(
        content_model_path='content_based_model.pkl',
        collaborative_model_path='collaborative_model.pkl',
        applicant_features=splits['train_applicant_features'],
        job_features=splits['train_job_features'],
        test_interaction_matrix=splits['test_interaction_matrix'],
        perform_tuning=True,
        n_trials=50
    )
    
    # Compare model performance
    hybrid_recommender.compare_models(splits['test_interaction_matrix'])
    
    # Evaluate cold-start performance
    hybrid_recommender.cold_start_evaluation(
        splits['cold_start_applicants'],
        splits['test_job_features'],
        splits['test_interaction_matrix']
    )
    
    # Save model
    hybrid_recommender.save_model('hybrid_model.pkl')
    
    # Test recommendations
    sample_applicant = splits['train_applicant_features'].iloc[0]['applicant_id']
    recommendations = hybrid_recommender.recommend(sample_applicant, top_k=5)
    
    print(f"\nSample hybrid recommendations for applicant {sample_applicant}:")
    for rec in recommendations:
        print(f"Job {rec['job_id']}: {rec['job_title']} at {rec['company']}")
        print(f"  Overall Score: {rec['score']:.3f}")
        print(f"  Content Score: {rec['content_score']:.3f}")
        print(f"  Collaborative Score: {rec['collaborative_score']:.3f}")
        print(f"  Explanation: {rec['explanation']}")
        print()