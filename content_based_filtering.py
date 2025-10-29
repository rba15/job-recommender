import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import ndcg_score
import pickle
import json

class ContentBasedRecommender:
    def __init__(self):
        self.feature_weights = None
        self.scalers = {}
        self.tfidf_vectorizers = {}
        self.feature_importance = {}
        
    def prepare_features(self, applicant_features, job_features):
        """Prepare numerical and categorical features for content-based matching"""
        print("Preparing features for content-based filtering...")
        
        # Select and scale numerical features
        numerical_features_applicant = [
            'experience_cleaned', 'education_score', 'skills_count', 
            'skill_diversity', 'profile_completeness'
        ]
        
        numerical_features_job = [
            'min_experience_cleaned', 'education_requirement_score',
            'required_skills_count', 'job_attractiveness', 'salary_avg'
        ]
        
        # Scale numerical features
        for feature in numerical_features_applicant:
            if feature in applicant_features.columns:
                scaler = StandardScaler()
                applicant_features[f'{feature}_scaled'] = scaler.fit_transform(
                    applicant_features[[feature]].fillna(0)
                )
                self.scalers[f'applicant_{feature}'] = scaler
        
        for feature in numerical_features_job:
            if feature in job_features.columns:
                scaler = StandardScaler()
                job_features[f'{feature}_scaled'] = scaler.fit_transform(
                    job_features[[feature]].fillna(0)
                )
                self.scalers[f'job_{feature}'] = scaler
        
        return applicant_features, job_features
    
    def compute_similarity_matrices(self, applicant_features, job_features):
        """Compute various similarity matrices"""
        print("Computing similarity matrices...")
        
        similarity_matrices = {}
        
        # 1. Skill similarity using TF-IDF
        if 'skills_cleaned' in applicant_features.columns and 'required_skills_cleaned' in job_features.columns:
            # Combine skills for TF-IDF
            all_skills = pd.concat([
                applicant_features['skills_cleaned'].fillna(''),
                job_features['required_skills_cleaned'].fillna('')
            ])
            
            tfidf = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=2
            )
            
            all_skills_tfidf = tfidf.fit_transform(all_skills)
            self.tfidf_vectorizers['skills'] = tfidf
            
            # Split back
            n_applicants = len(applicant_features)
            applicant_skills_tfidf = all_skills_tfidf[:n_applicants]
            job_skills_tfidf = all_skills_tfidf[n_applicants:]
            
            similarity_matrices['skill_similarity'] = cosine_similarity(
                applicant_skills_tfidf, job_skills_tfidf
            )
        
        # 2. Experience compatibility
        exp_compatibility = np.zeros((len(applicant_features), len(job_features)))
        for i, applicant_row in applicant_features.iterrows():
            for j, job_row in job_features.iterrows():
                applicant_exp = applicant_row.get('experience_cleaned', 0)
                job_min_exp = job_row.get('min_experience_cleaned', 0)
                
                if applicant_exp >= job_min_exp:
                    exp_compatibility[i, j] = 1.0
                else:
                    exp_compatibility[i, j] = max(0, applicant_exp / max(job_min_exp, 1))
        
        similarity_matrices['experience_compatibility'] = exp_compatibility
        
        # 3. Education compatibility
        edu_compatibility = np.zeros((len(applicant_features), len(job_features)))
        education_hierarchy = {
            'Not Specified': 0, 'Not Required': 0,
            'High School': 1, 'Associate': 2, 
            'Bachelor': 3, 'Master': 4, 'PhD': 5
        }
        
        for i, applicant_row in applicant_features.iterrows():
            for j, job_row in job_features.iterrows():
                applicant_edu = applicant_row.get('education_cleaned', 'Not Specified')
                job_req_edu = job_row.get('required_education_cleaned', 'Not Required')
                
                applicant_edu_score = education_hierarchy.get(applicant_edu, 0)
                job_edu_score = education_hierarchy.get(job_req_edu, 0)
                
                if applicant_edu_score >= job_edu_score:
                    edu_compatibility[i, j] = 1.0
                else:
                    edu_compatibility[i, j] = applicant_edu_score / max(job_edu_score, 1)
        
        similarity_matrices['education_compatibility'] = edu_compatibility
        
        # 4. Location compatibility
        location_compatibility = np.zeros((len(applicant_features), len(job_features)))
        for i, applicant_row in applicant_features.iterrows():
            for j, job_row in job_features.iterrows():
                applicant_country = applicant_row.get('country_cleaned')
                job_country = job_row.get('job_country_cleaned')
                
                if pd.notna(applicant_country) and pd.notna(job_country):
                    if applicant_country == job_country:
                        location_compatibility[i, j] = 1.0
                    else:
                        # Different country - lower compatibility
                        location_compatibility[i, j] = 0.3
        
        similarity_matrices['location_compatibility'] = location_compatibility
        
        # 5. Seniority level matching
        seniority_compatibility = np.zeros((len(applicant_features), len(job_features)))
        seniority_levels = {'Entry': 0, 'Junior': 1, 'Mid': 2, 'Senior': 3, 'Principal': 4}
        
        for i, applicant_row in applicant_features.iterrows():
            for j, job_row in job_features.iterrows():
                applicant_level = applicant_row.get('experience_level', 'Entry')
                job_level = job_row.get('seniority_level', 'Not Specified')
                
                applicant_score = seniority_levels.get(applicant_level, 0)
                job_score = seniority_levels.get(job_level, 0)
                
                if applicant_score >= job_score:
                    seniority_compatibility[i, j] = 1.0
                else:
                    seniority_compatibility[i, j] = applicant_score / max(job_score, 1)
        
        similarity_matrices['seniority_compatibility'] = seniority_compatibility
        
        return similarity_matrices
    
    def optimize_feature_weights(self, similarity_matrices, train_interaction_matrix, 
                               applicant_features, job_features, n_trials=50):
        """Optimize weights for different similarity matrices using grid search"""
        print("Optimizing feature weights...")
        
        if train_interaction_matrix is None:
            print("No training interaction matrix available for optimization")
            # Use default weights
            default_weights = {
                'skill_similarity': 0.4,
                'experience_compatibility': 0.25,
                'education_compatibility': 0.15,
                'location_compatibility': 0.1,
                'seniority_compatibility': 0.1
            }
            self.feature_weights = default_weights
            return default_weights
        
        # Get true interactions for evaluation
        true_interactions = train_interaction_matrix > 0
        
        best_score = -1
        best_weights = {}
        
        for trial in range(n_trials):
            # Generate random weights that sum to 1
            weights = np.random.dirichlet(np.ones(len(similarity_matrices)))
            weight_dict = dict(zip(similarity_matrices.keys(), weights))
            
            # Compute combined score
            combined_score = self.combine_similarity_matrices(similarity_matrices, weight_dict)
            
            # Evaluate using NDCG
            try:
                ndcg = self.evaluate_content_model(combined_score, true_interactions, k=10)
                
                if ndcg > best_score:
                    best_score = ndcg
                    best_weights = weight_dict
                    print(f"Trial {trial + 1}: NDCG = {ndcg:.4f}, Weights = {weight_dict}")
            except:
                continue
        
        self.feature_weights = best_weights
        print(f"Best weights: {best_weights}")
        print(f"Best NDCG: {best_score:.4f}")
        
        return best_weights
    
    def combine_similarity_matrices(self, similarity_matrices, weights):
        """Combine multiple similarity matrices with given weights"""
        combined_score = np.zeros_like(list(similarity_matrices.values())[0])
        
        total_weight = 0
        for feature, matrix in similarity_matrices.items():
            if feature in weights:
                combined_score += weights[feature] * matrix
                total_weight += weights[feature]
        
        if total_weight > 0:
            combined_score /= total_weight
        
        return combined_score
    
    def evaluate_content_model(self, predicted_scores, true_interactions, k=10):
        """Evaluate content-based model using NDCG"""
        ndcg_scores = []
        
        for i in range(len(predicted_scores)):
            user_scores = predicted_scores[i]
            user_true = true_interactions[i]
            
            if np.sum(user_true) > 0:  # Only evaluate users with true interactions
                try:
                    ndcg = ndcg_score([user_true], [user_scores], k=k)
                    ndcg_scores.append(ndcg)
                except:
                    continue
        
        return np.mean(ndcg_scores) if ndcg_scores else 0
    
    def train(self, applicant_features, job_features, train_interaction_matrix=None):
        """Train the content-based recommender"""
        print("Training content-based recommender...")
        
        # Prepare features
        applicant_features, job_features = self.prepare_features(applicant_features, job_features)
        
        # Compute similarity matrices
        similarity_matrices = self.compute_similarity_matrices(applicant_features, job_features)
        
        # Optimize weights
        self.optimize_feature_weights(similarity_matrices, train_interaction_matrix, 
                                    applicant_features, job_features)
        
        # Compute final combined scores
        final_scores = self.combine_similarity_matrices(similarity_matrices, self.feature_weights)
        
        self.similarity_matrices = similarity_matrices
        self.final_scores = final_scores
        self.applicant_features = applicant_features
        self.job_features = job_features
        
        return final_scores
    
    def recommend(self, applicant_id, top_k=10, applicant_features=None, job_features=None):
        """Generate recommendations for a specific applicant"""
        if applicant_features is None:
            applicant_features = self.applicant_features
        if job_features is None:
            job_features = self.job_features
        
        # Find applicant index
        applicant_idx = applicant_features[applicant_features['applicant_id'] == applicant_id].index
        if len(applicant_idx) == 0:
            print(f"Applicant {applicant_id} not found")
            return []
        
        applicant_idx = applicant_idx[0]
        
        # Get scores for this applicant
        applicant_scores = self.final_scores[applicant_idx]
        
        # Get top-k job indices
        top_job_indices = np.argsort(applicant_scores)[::-1][:top_k]
        
        recommendations = []
        for job_idx in top_job_indices:
            job_id = job_features.iloc[job_idx]['job_id']
            score = applicant_scores[job_idx]
            job_title = job_features.iloc[job_idx].get('job_title_cleaned', 'Unknown')
            company = job_features.iloc[job_idx].get('company_cleaned', 'Unknown')
            
            recommendations.append({
                'job_id': job_id,
                'score': score,
                'job_title': job_title,
                'company': company
            })
        
        return recommendations
    
    def save_model(self, filepath='content_based_model.pkl'):
        """Save the trained model"""
        model_data = {
            'feature_weights': self.feature_weights,
            'scalers': self.scalers,
            'tfidf_vectorizers': self.tfidf_vectorizers,
            'similarity_matrices': self.similarity_matrices,
            'final_scores': self.final_scores,
            'applicant_features': self.applicant_features,
            'job_features': self.job_features
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='content_based_model.pkl'):
        """Load a trained model"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.feature_weights = model_data['feature_weights']
        self.scalers = model_data['scalers']
        self.tfidf_vectorizers = model_data['tfidf_vectorizers']
        self.similarity_matrices = model_data['similarity_matrices']
        self.final_scores = model_data['final_scores']
        self.applicant_features = model_data['applicant_features']
        self.job_features = model_data['job_features']
        
        print(f"Model loaded from {filepath}")

# Usage
if __name__ == "__main__":
    # Load splits
    splits = {}
    splits['train_applicant_features'] = pd.read_csv('splits/train_applicant_features.csv')
    splits['train_job_features'] = pd.read_csv('splits/train_job_features.csv')
    splits['train_interaction_matrix'] = np.load('splits/train_interaction_matrix.npy')
    
    # Train content-based model
    content_recommender = ContentBasedRecommender()
    content_scores = content_recommender.train(
        splits['train_applicant_features'],
        splits['train_job_features'],
        splits['train_interaction_matrix']
    )
    
    # Save model
    content_recommender.save_model('content_based_model.pkl')
    
    # Test recommendations
    sample_applicant = splits['train_applicant_features'].iloc[0]['applicant_id']
    recommendations = content_recommender.recommend(sample_applicant, top_k=5)
    
    print(f"\nSample recommendations for applicant {sample_applicant}:")
    for rec in recommendations:
        print(f"Job {rec['job_id']}: {rec['job_title']} at {rec['company']} (Score: {rec['score']:.3f})")