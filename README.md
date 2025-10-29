# JOB-Recommender: Intelligent Job Recommendation System

A hybrid recommendation system that matches job applicants with suitable positions using advanced machine learning techniques. Combines content-based filtering and collaborative filtering with optimized hyperparameters for superior recommendation quality. This project was used to recommend jobs in the Arab region based on region-wide jobs, applicants, and application data. The data is *not* available for access.

## Features

- Hybrid Recommendation Engine: Combines content-based and collaborative filtering
- Advanced Preprocessing: Comprehensive data cleaning and feature engineering
- Hyperparameter Optimization: Automated tuning using Optuna and GridSearch
- Cold-Start Handling: Specialized approaches for new users or jobs
- Explainable AI: Provides reasoning behind recommendations
- Multiple Evaluation Metrics: Precision, Recall, NDCG, Coverage
- JSON Configuration: Secure database and model configuration management
- Production Ready: Model serialization and deployment-ready code
- Environment Variables: Support for different deployment environments

## Model Architecture

```mermaid
graph TB
    A[Raw Data] --> B[Data Preprocessing]
    B --> C[Content-Based Filtering]
    B --> D[Collaborative Filtering]
    C --> E[Hybrid Recommender]
    D --> E
    E --> F[Optimized Recommendations]
    E --> G[Explanation Generation]
    
    H[JSON Config] --> B
    H --> C
    H --> D
    H --> E
    
    I[Environment Variables] --> H
```

## Installation

### Prerequisites
- Python 3.8+
- MS SQL Server with ODBC Driver 17
- 8GB+ RAM (for large datasets)

### Quick Setup

1. Clone the repository
```bash
git clone https://github.com/rba15/job-recommender.git
cd JobRecAI
```

2. Create virtual environment
```bash
python -m venv jobrecai_env
source jobrecai_env/bin/activate  # On Windows: jobrecai_env\Scripts\activate
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

4. Configure Database Connection

Create `config/database_config.json`:
```json
{
  "database": {
    "driver": "ODBC Driver 17 for SQL Server",
    "server": "localhost",
    "database": "JobRecAI",
    "username": "your_username",
    "password": "your_password",
    "port": 1433,
    "trusted_connection": false,
    "timeout": 30,
    "encrypt": false
  },
  "model": {
    "test_size": 0.2,
    "random_state": 42,
    "n_trials": 50,
    "recommendation_top_k": 10
  }
}
```

Or use environment variables (recommended for production):
```bash
cp .env.example .env
```

## Project Structure

```
JobRecAI/
├── data_preprocessing.py
├── train_test_split.py
├── content_based_filtering.py
├── collaborative_filtering.py
├── hybrid_recommender.py
├── main.py
├── requirements.txt
├── config/
│   ├── database_config.json
│   ├── config_manager.py
│   └── advanced_config_manager.py
├── models/
├── splits/
└── results/
```

## Quick Start

### Option A: JSON Configuration (Development)
```json
{
  "database": {
    "server": "your-server.database.windows.net",
    "database": "JobRecAI",
    "username": "your_username",
    "password": "your_password"
  }
}
```

### Option B: Environment Variables (Production)
```bash
DB_SERVER=your-production-server
DB_NAME=JobRecAI_Production
DB_USERNAME=prod_user
DB_PASSWORD=secure_password
DB_PORT=1433
```

### Run the Complete Pipeline

```python
from main import main
main()
```

### Generate Recommendations

```python
from hybrid_recommender import HybridRecommender

recommender = HybridRecommender()
recommender.load_model('models/hybrid_model.pkl')

recommendations = recommender.recommend(applicant_id=12345, top_k=10)

for i, rec in enumerate(recommendations, 1):
    print(f"{i}. {rec['job_title']} at {rec['company']}")
    print(f"   Overall Score: {rec['score']:.3f}")
    print(f"   {rec['explanation']}")
```

## Configuration Options

### Database Configuration
```json
{
  "database": {
    "driver": "ODBC Driver 17 for SQL Server",
    "server": "localhost",
    "database": "JobRecAI",
    "username": "${DB_USERNAME}",
    "password": "${DB_PASSWORD}",
    "port": "${DB_PORT:1433}",
    "trusted_connection": false,
    "timeout": 30,
    "encrypt": true
  }
}
```

### Model Configuration
```json
{
  "model": {
    "test_size": 0.2,
    "random_state": 42,
    "n_trials": 100,
    "recommendation_top_k": 10,
    "content_weight_range": [0.1, 0.9],
    "collaborative_weight_range": [0.1, 0.9]
  }
}
```
