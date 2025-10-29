import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, ndcg_score
from sklearn.decomposition import NMF, TruncatedSVD
import scipy.sparse as sp
from surprise import Dataset, Reader, SVD, KNNBasic, CoClustering
from surprise.model_selection import GridSearchCV, cross_validate
import pickle
import warnings
warnings.filterwarnings('ignore')

class CollaborativeFilteringRecommender:
    def __init__(self, model_type='svd', n_factors=50, random_state=42):
        self.model_type = model_type
        self.n_factors = n_factors
        self.random_state = random_state
        self.model = None
        self.user_factors = None
        self.item_factors = None
        self.user_map = None
        self.item_map = None
        
    def prepare_surprise_data(self, interaction_matrix, applicant_features, job_features):
        """Prepare data for Surprise library"""
        print("Preparing data for collaborative filtering...")
        
        # Create user-item ratings matrix in Surprise format
        rows, cols = np.where(interaction_matrix > 0)
        ratings = []
        
        for i, j in zip(rows, cols):
            ratings.append({
                'user': i,
                'item': j,
                'rating': interaction_matrix[i, j]
            })
        
        # Create DataFrame
        ratings_df = pd.DataFrame(ratings)
        
        # Define rating scale
        reader = Reader(rating_scale=(0, 1))
        data = Dataset.load_from_df(ratings_df[['user', 'item', 'rating']], reader)
        
        # Create mappings
        self.user_map = {idx: applicant_features.iloc[idx]['applicant_id'] 
                        for idx in range(len(applicant_features))}
        self.item_map = {idx: job_features.iloc[idx]['job_id'] 
                        for idx in range(len(job_features))}
        
        return data, ratings_df
    
    def hyperparameter_tuning(self, data, ratings_df):
        """Perform hyperparameter tuning for collaborative filtering"""
        print("Performing hyperparameter tuning...")
        
        if self.model_type == 'svd':
            param_grid = {
                'n_factors': [20, 50, 100],
                'n_epochs': [20, 30],
                'lr_all': [0.002, 0.005],
                'reg_all': [0.02, 0.1]
            }
            gs = GridSearchCV(SVD, param_grid, measures=['rmse', 'mae'], cv=3, n_jobs=-1)
            gs.fit(data)
            
            print(f"Best SVD RMSE: {gs.best_score['rmse']:.4f}")
            print(f"Best parameters: {gs.best_params['rmse']}")
            
            self.model = gs.best_estimator['rmse']
            
        elif self.model_type == 'knn':
            param_grid = {
                'k': [20, 40, 60],
                'sim_options': {
                    'name': ['msd', 'cosine', 'pearson'],
                    'user_based': [False, True]  # Item-based vs User-based
                }
            }
            gs = GridSearchCV(KNNBasic, param_grid, measures=['rmse', 'mae'], cv=3, n_jobs=-1)
            gs.fit(data)
            
            print(f"Best KNN RMSE: {gs.best_score['rmse']:.4f}")
            print(f"Best parameters: {gs.best_params['rmse']}")
            
            self.model = gs.best_estimator['rmse']
            
        elif self.model_type == 'coclustering':
            param_grid = {
                'n_cltr_u': [3, 5, 7],
                'n_cltr_i': [3, 5, 7],
                'n_epochs': [20, 30]
            }
            gs = GridSearchCV(CoClustering, param_grid, measures=['rmse', 'mae'], cv=3, n_jobs=-1)
            gs.fit(data)
            
            print(f"Best CoClustering RMSE: {gs.best_score['rmse']:.4f}")
            print(f"Best parameters: {gs.best_params['rmse']}")
            
            self.model = gs.best_estimator['rmse']
        
        return gs.best_score['rmse']
    
    def train_matrix_factorization(self, interaction_matrix):
        """Train matrix factorization models (NMF or SVD)"""
        print("Training matrix factorization model...")
        
        # Convert to sparse matrix
        sparse_matrix = sp.csr_matrix(interaction_matrix)
        
        if self.model_type == 'nmf':
            model = NMF(
                n_components=self.n_factors,
                init='random',
                random_state=self.random_state,
                max_iter=100
            )
            self.user_factors = model.fit_transform(sparse_matrix)
            self.item_factors = model.components_.T
            
        elif self.model_type == 'svd_sklearn':
            model = TruncatedSVD(
                n_components=self.n_factors,
                random_state=self.random_state
            )
            self.user_factors = model.fit_transform(sparse_matrix)
            self.item_factors = model.components_.T
        
        self.model = model
        return self.user_factors, self.item_factors
    
    def predict_ratings(self, user_factors, item_factors):
        """Predict ratings using factor matrices"""
        return np.dot(user_factors, item_factors.T)
    
    def evaluate_model(self, test_interaction_matrix, method='surprise'):
        """Evaluate the collaborative filtering model"""
        print("Evaluating collaborative filtering model...")
        
        if method == 'surprise' and self.model is not None:
            # For Surprise models, we need to use their built-in evaluation
            # This would typically be done during cross-validation
            return None
        
        # For matrix factorization models
        if self.user_factors is not None and self.item_factors is not None:
            predicted_ratings = self.predict_ratings(self.user_factors, self.item_factors)
            
            # Calculate RMSE on test interactions
            test_mask = test_interaction_matrix > 0
            if np.sum(test_mask) > 0:
                rmse = np.sqrt(mean_squared_error(
                    test_interaction_matrix[test_mask],
                    predicted_ratings[test_mask]
                ))
                print(f"Test RMSE: {rmse:.4f}")
                return rmse
        
        return None
    
    def train(self, interaction_matrix, applicant_features, job_features, 
              test_interaction_matrix=None, use_surprise=True):
        """Train the collaborative filtering model"""
        print(f"Training {self.model_type} collaborative filtering model...")
        
        if use_surprise and self.model_type in ['svd', 'knn', 'coclustering']:
            # Use Surprise library
            data, ratings_df = self.prepare_surprise_data(
                interaction_matrix, applicant_features, job_features
            )
            
            # Hyperparameter tuning
            best_rmse = self.hyperparameter_tuning(data, ratings_df)
            
            # Train on full dataset
            trainset = data.build_full_trainset()
            self.model.fit(trainset)
            
            # Store factor matrices for SVD
            if self.model_type == 'svd':
                self.user_factors = self.model.pu
                self.item_factors = self.model.qi
            
            return best_rmse
            
        else:
            # Use scikit-learn matrix factorization
            user_factors, item_factors = self.train_matrix_factorization(interaction_matrix)
            
            # Evaluate if test set is provided
            if test_interaction_matrix is not None:
                self.evaluate_model(test_interaction_matrix, method='matrix_factorization')
            
            return user_factors, item_factors
    
    def recommend(self, applicant_id, applicant_features, job_features, top_k=10):
        """Generate recommendations for a specific applicant"""
        # Find applicant index
        applicant_idx = applicant_features[applicant_features['applicant_id'] == applicant_id].index
        if len(applicant_idx) == 0:
            print(f"Applicant {applicant_id} not found")
            return []
        
        applicant_idx = applicant_idx[0]
        
        if self.model_type in ['svd', 'knn', 'coclustering'] and self.model is not None:
            # Use Surprise for predictions
            predictions = []
            for job_idx in range(len(job_features)):
                pred = self.model.predict(applicant_idx, job_idx)
                predictions.append(pred.est)
            
            predictions = np.array(predictions)
            
        else:
            # Use matrix factorization predictions
            if self.user_factors is not None and self.item_factors is not None:
                user_vector = self.user_factors[applicant_idx]
                predictions = np.dot(user_vector, self.item_factors.T)
            else:
                print("Model not trained properly")
                return []
        
        # Get top-k recommendations
        top_job_indices = np.argsort(predictions)[::-1][:top_k]
        
        recommendations = []
        for job_idx in top_job_indices:
            job_id = job_features.iloc[job_idx]['job_id']
            score = predictions[job_idx]
            job_title = job_features.iloc[job_idx].get('job_title_cleaned', 'Unknown')
            company = job_features.iloc[job_idx].get('company_cleaned', 'Unknown')
            
            recommendations.append({
                'job_id': job_id,
                'score': score,
                'job_title': job_title,
                'company': company
            })
        
        return recommendations
    
    def save_model(self, filepath='collaborative_model.pkl'):
        """Save the trained model"""
        model_data = {
            'model_type': self.model_type,
            'model': self.model,
            'user_factors': self.user_factors,
            'item_factors': self.item_factors,
            'user_map': self.user_map,
            'item_map': self.item_map,
            'n_factors': self.n_factors,
            'random_state': self.random_state
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='collaborative_model.pkl'):
        """Load a trained model"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model_type = model_data['model_type']
        self.model = model_data['model']
        self.user_factors = model_data['user_factors']
        self.item_factors = model_data['item_factors']
        self.user_map = model_data['user_map']
        self.item_map = model_data['item_map']
        self.n_factors = model_data['n_factors']
        self.random_state = model_data['random_state']
        
        print(f"Model loaded from {filepath}")

# Ensemble Collaborative Filtering
class EnsembleCollaborativeFiltering:
    def __init__(self, models=None):
        self.models = models or ['svd', 'knn', 'coclustering']
        self.trained_models = {}
        self.weights = {}
        
    def train_ensemble(self, interaction_matrix, applicant_features, job_features):
        """Train multiple collaborative filtering models"""
        print("Training ensemble collaborative filtering...")
        
        for model_type in self.models:
            print(f"Training {model_type}...")
            cf_model = CollaborativeFilteringRecommender(model_type=model_type)
            cf_model.train(interaction_matrix, applicant_features, job_features)
            self.trained_models[model_type] = cf_model
        
        # Initialize equal weights
        self.weights = {model: 1.0/len(self.models) for model in self.models}
        
    def optimize_weights(self, test_interaction_matrix, applicant_features, job_features):
        """Optimize ensemble weights using validation set"""
        print("Optimizing ensemble weights...")
        
        # This would involve evaluating each model on validation set
        # and setting weights proportional to performance
        # For simplicity, using equal weights
        pass
    
    def recommend(self, applicant_id, applicant_features, job_features, top_k=10):
        """Generate ensemble recommendations"""
        all_predictions = []
        
        for model_type, model in self.trained_models.items():
            recommendations = model.recommend(applicant_id, applicant_features, job_features, top_k*2)
            all_predictions.extend(recommendations)
        
        # Aggregate scores by job_id
        job_scores = {}
        for rec in all_predictions:
            job_id = rec['job_id']
            if job_id not in job_scores:
                job_scores[job_id] = []
            job_scores[job_id].append(rec['score'])
        
        # Average scores across models
        final_recommendations = []
        for job_id, scores in job_scores.items():
            avg_score = np.mean(scores)
            job_info = next(rec for rec in all_predictions if rec['job_id'] == job_id)
            final_recommendations.append({
                'job_id': job_id,
                'score': avg_score,
                'job_title': job_info['job_title'],
                'company': job_info['company']
            })
        
        # Sort by average score and return top-k
        final_recommendations.sort(key=lambda x: x['score'], reverse=True)
        return final_recommendations[:top_k]

# Usage
if __name__ == "__main__":
    # Load splits
    splits = {}
    splits['train_applicant_features'] = pd.read_csv('splits/train_applicant_features.csv')
    splits['train_job_features'] = pd.read_csv('splits/train_job_features.csv')
    splits['train_interaction_matrix'] = np.load('splits/train_interaction_matrix.npy')
    splits['test_interaction_matrix'] = np.load('splits/test_interaction_matrix.npy')
    
    # Train collaborative filtering model
    cf_recommender = CollaborativeFilteringRecommender(model_type='svd')
    cf_recommender.train(
        splits['train_interaction_matrix'],
        splits['train_applicant_features'],
        splits['train_job_features'],
        splits['test_interaction_matrix']
    )
    
    # Save model
    cf_recommender.save_model('collaborative_model.pkl')
    
    # Test recommendations
    sample_applicant = splits['train_applicant_features'].iloc[0]['applicant_id']
    recommendations = cf_recommender.recommend(
        sample_applicant,
        splits['train_applicant_features'],
        splits['train_job_features'],
        top_k=5
    )
    
    print(f"\nSample recommendations for applicant {sample_applicant}:")
    for rec in recommendations:
        print(f"Job {rec['job_id']}: {rec['job_title']} at {rec['company']} (Score: {rec['score']:.3f})")