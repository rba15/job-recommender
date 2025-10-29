import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import pickle
import os

class RecommenderSplitter:
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state
        
    def split_interaction_data(self, interaction_matrix, applications_df):
        """Split interaction data for collaborative filtering"""
        print("Splitting interaction data...")
        
        if interaction_matrix is None:
            print("No interaction matrix available")
            return None, None
        
        # Get non-zero interactions
        rows, cols = np.where(interaction_matrix > 0)
        interaction_pairs = list(zip(rows, cols))
        interaction_values = [interaction_matrix[i, j] for i, j in interaction_pairs]
        
        # Split interaction pairs
        train_pairs, test_pairs, train_values, test_values = train_test_split(
            interaction_pairs, interaction_values, 
            test_size=self.test_size, 
            random_state=self.random_state,
            stratify=None  # Can't stratify with continuous values easily
        )
        
        # Create train and test matrices
        train_matrix = np.zeros_like(interaction_matrix)
        test_matrix = np.zeros_like(interaction_matrix)
        
        for (i, j), value in zip(train_pairs, train_values):
            train_matrix[i, j] = value
            
        for (i, j), value in zip(test_pairs, test_values):
            test_matrix[i, j] = value
        
        print(f"Train interactions: {len(train_pairs)}")
        print(f"Test interactions: {len(test_pairs)}")
        
        return train_matrix, test_matrix
    
    def split_content_data(self, applicant_features, job_features, applications_df):
        """Split data for content-based filtering with time-aware split"""
        print("Splitting content data...")
        
        # For content-based, we need to ensure we have applicants and jobs in both sets
        # Use time-based split if application date is available
        if 'application_date' in applications_df.columns and not applications_df.empty:
            # Sort by date and split temporally
            applications_sorted = applications_df.sort_values('application_date')
            split_idx = int(len(applications_sorted) * (1 - self.test_size))
            
            train_applications = applications_sorted.iloc[:split_idx]
            test_applications = applications_sorted.iloc[split_idx:]
            
            # Get unique applicants and jobs from each split
            train_applicant_ids = train_applications['applicant_id'].unique()
            test_applicant_ids = test_applications['applicant_id'].unique()
            
            train_job_ids = train_applications['job_id'].unique()
            test_job_ids = test_applications['job_id'].unique()
            
        else:
            # Random split of applicants
            all_applicant_ids = applicant_features['applicant_id'].unique()
            train_applicant_ids, test_applicant_ids = train_test_split(
                all_applicant_ids, 
                test_size=self.test_size, 
                random_state=self.random_state
            )
            
            # Use all jobs in both sets for content-based
            train_job_ids = job_features['job_id'].unique()
            test_job_ids = job_features['job_id'].unique()
        
        # Create splits
        train_applicant_features = applicant_features[
            applicant_features['applicant_id'].isin(train_applicant_ids)
        ]
        test_applicant_features = applicant_features[
            applicant_features['applicant_id'].isin(test_applicant_ids)
        ]
        
        train_job_features = job_features[
            job_features['job_id'].isin(train_job_ids)
        ]
        test_job_features = job_features[
            job_features['job_id'].isin(test_job_ids)
        ]
        
        print(f"Train applicants: {len(train_applicant_features)}")
        print(f"Test applicants: {len(test_applicant_features)}")
        print(f"Train jobs: {len(train_job_features)}")
        print(f"Test jobs: {len(test_job_features)}")
        
        return (train_applicant_features, test_applicant_features, 
                train_job_features, test_job_features)
    
    def create_cold_start_split(self, applicant_features, job_features, applications_df, cold_start_ratio=0.3):
        """Create split specifically for cold-start evaluation"""
        print("Creating cold-start split...")
        
        # Identify cold-start users (those with few interactions)
        if not applications_df.empty:
            user_interaction_count = applications_df.groupby('applicant_id').size()
            cold_start_users = user_interaction_count[user_interaction_count <= 2].index.tolist()
            
            # If not enough cold-start users, take the bottom cold_start_ratio
            if len(cold_start_users) < len(user_interaction_count) * cold_start_ratio:
                cold_start_users = user_interaction_count.nsmallest(
                    int(len(user_interaction_count) * cold_start_ratio)
                ).index.tolist()
        else:
            # Randomly select cold-start users
            all_applicants = applicant_features['applicant_id'].unique()
            cold_start_users = np.random.choice(
                all_applicants, 
                size=int(len(all_applicants) * cold_start_ratio),
                replace=False
            )
        
        # Split into warm and cold start
        warm_applicants = applicant_features[
            ~applicant_features['applicant_id'].isin(cold_start_users)
        ]
        cold_applicants = applicant_features[
            applicant_features['applicant_id'].isin(cold_start_users)
        ]
        
        print(f"Warm-start applicants: {len(warm_applicants)}")
        print(f"Cold-start applicants: {len(cold_applicants)}")
        
        return warm_applicants, cold_applicants
    
    def save_splits(self, splits, output_dir='splits'):
        """Save all splits to files"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        for name, data in splits.items():
            if data is not None:
                if isinstance(data, pd.DataFrame):
                    data.to_csv(f'{output_dir}/{name}.csv', index=False)
                elif isinstance(data, np.ndarray):
                    np.save(f'{output_dir}/{name}.npy', data)
                else:
                    with open(f'{output_dir}/{name}.pkl', 'wb') as f:
                        pickle.dump(data, f)
        
        print(f"Splits saved to {output_dir}/")
    
    def perform_complete_split(self, processed_data):
        """Perform all types of splits for comprehensive evaluation"""
        print("Performing comprehensive train-test splits...")
        
        applicant_features = processed_data['applicant_features']
        job_features = processed_data['job_features']
        applications = processed_data['applications']
        interaction_matrix = processed_data['interaction_matrix']
        
        splits = {}
        
        # 1. Interaction matrix split (for collaborative filtering)
        if interaction_matrix is not None:
            train_interaction, test_interaction = self.split_interaction_data(
                interaction_matrix, applications
            )
            splits['train_interaction_matrix'] = train_interaction
            splits['test_interaction_matrix'] = test_interaction
        
        # 2. Content data split (for content-based filtering)
        (train_applicant_features, test_applicant_features,
         train_job_features, test_job_features) = self.split_content_data(
            applicant_features, job_features, applications
        )
        
        splits.update({
            'train_applicant_features': train_applicant_features,
            'test_applicant_features': test_applicant_features,
            'train_job_features': train_job_features,
            'test_job_features': test_job_features
        })
        
        # 3. Cold-start split (for cold-start evaluation)
        warm_applicants, cold_applicants = self.create_cold_start_split(
            applicant_features, job_features, applications
        )
        
        splits.update({
            'warm_start_applicants': warm_applicants,
            'cold_start_applicants': cold_applicants
        })
        
        # 4. Save metadata about splits
        splits['split_metadata'] = {
            'test_size': self.test_size,
            'random_state': self.random_state,
            'total_applicants': len(applicant_features),
            'total_jobs': len(job_features),
            'total_interactions': np.count_nonzero(interaction_matrix) if interaction_matrix is not None else 0
        }
        
        self.save_splits(splits)
        return splits

# Usage
if __name__ == "__main__":
    # Load processed data
    with open('processed_data.pkl', 'rb') as f:
        processed_data = pickle.load(f)
    
    # Create splitter
    splitter = RecommenderSplitter(test_size=0.2, random_state=42)
    splits = splitter.perform_complete_split(processed_data)
    
    print("Train-test splitting completed!")