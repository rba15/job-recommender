import pandas as pd
import numpy as np
import pickle
from train_test_split import RecommenderSplitter
from content_based_filtering import ContentBasedRecommender
from collaborative_filtering import CollaborativeFilteringRecommender
from hybrid_recommender import HybridRecommender
from config.config_manager import config_manager

def main():
    print("=== Job Recommender System ===")
    
    # Load configuration
    model_config = config_manager.get('model', {})
    test_size = model_config.get('test_size', 0.2)
    random_state = model_config.get('random_state', 42)
    n_trials = model_config.get('n_trials', 50)
    
    # Load processed data
    try:
        with open('processed_data.pkl', 'rb') as f:
            processed_data = pickle.load(f)
        print("Processed data loaded successfully")
    except FileNotFoundError:
        print("Please run the preprocessing script first")
        return
    
    # Step 1: Train-Test Split
    print("\n1. Performing train-test split...")
    splitter = RecommenderSplitter(test_size=test_size, random_state=random_state)
    splits = splitter.perform_complete_split(processed_data)
    
    # Step 2: Content-Based Filtering
    print("\n2. Training content-based recommender...")
    content_recommender = ContentBasedRecommender()
    content_scores = content_recommender.train(
        splits['train_applicant_features'],
        splits['train_job_features'],
        splits['train_interaction_matrix']
    )
    content_recommender.save_model('content_based_model.pkl')
    
    # Step 3: Collaborative Filtering
    print("\n3. Training collaborative filtering recommender...")
    cf_recommender = CollaborativeFilteringRecommender(model_type='svd')
    cf_recommender.train(
        splits['train_interaction_matrix'],
        splits['train_applicant_features'],
        splits['train_job_features'],
        splits['test_interaction_matrix']
    )
    cf_recommender.save_model('collaborative_model.pkl')
    
    # Step 4: Hybrid Recommender
    print("\n4. Training hybrid recommender...")
    hybrid_recommender = HybridRecommender()
    hybrid_recommender.train(
        content_model_path='content_based_model.pkl',
        collaborative_model_path='collaborative_model.pkl',
        applicant_features=splits['train_applicant_features'],
        job_features=splits['train_job_features'],
        test_interaction_matrix=splits['test_interaction_matrix'],
        perform_tuning=True,
        n_trials=n_trials
    )
    
    # Compare all models
    print("\n5. Comparing model performance...")
    hybrid_recommender.compare_models(splits['test_interaction_matrix'])
    
    # Save final hybrid model
    hybrid_recommender.save_model('hybrid_model.pkl')
    
    print("\n=== Training Complete ===")
    print("Models saved:")
    print("- content_based_model.pkl")
    print("- collaborative_model.pkl") 
    print("- hybrid_model.pkl")
    print("- hybrid_model_metrics.json")

if __name__ == "__main__":
    main()