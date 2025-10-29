import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import pyodbc
import warnings
from config.config_manager import config_manager
warnings.filterwarnings('ignore')

class JobDataPreprocessor:
    def __init__(self, config_path: str = None):
        # Load configuration
        if config_path:
            from config.config_manager import ConfigManager
            self.config_manager = ConfigManager(config_path)
        else:
            from config.config_manager import config_manager
            self.config_manager = config_manager
            
        self.conn = None
        self.label_encoders = {}
        self.scalers = {}
        self.tfidf_vectorizers = {}
        self.country_mapping = {}
        
    def connect_to_database(self):
        """Establish database connection using JSON configuration"""
        try:
            connection_string = self.config_manager.get_connection_string()
            self.conn = pyodbc.connect(connection_string)
            print("Successfully connected to database using JSON configuration")
        except Exception as e:
            print(f"Error connecting to database: {e}")
            print(f"Connection string used: {self.config_manager.get_connection_string()}")
            raise
    
    # ... rest of the class remains the same ...