import json
import os
from typing import Dict, Any

class ConfigManager:
    def __init__(self, config_path: str = "config/database_config.json"):
        self.config_path = config_path
        self._config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from JSON file"""
        try:
            with open(self.config_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found at {self.config_path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in configuration file: {e}")
    
    def get_database_config(self) -> Dict[str, Any]:
        """Get database configuration"""
        return self._config.get('database', {})
    
    def get_connection_string(self) -> str:
        """Build connection string from configuration"""
        db_config = self.get_database_config()
        
        connection_parts = []
        
        # Required parameters
        if 'driver' in db_config:
            connection_parts.append(f"DRIVER={{{db_config['driver']}}}")
        if 'server' in db_config:
            connection_parts.append(f"SERVER={db_config['server']}")
        if 'database' in db_config:
            connection_parts.append(f"DATABASE={db_config['database']}")
        
        # Authentication
        if db_config.get('trusted_connection', False):
            connection_parts.append("Trusted_Connection=yes")
        else:
            if 'username' in db_config:
                connection_parts.append(f"UID={db_config['username']}")
            if 'password' in db_config:
                connection_parts.append(f"PWD={db_config['password']}")
        
        # Optional parameters
        if 'port' in db_config:
            connection_parts.append(f"PORT={db_config['port']}")
        if 'timeout' in db_config:
            connection_parts.append(f"TIMEOUT={db_config['timeout']}")
        if 'encrypt' in db_config:
            connection_parts.append(f"ENCRYPT={'yes' if db_config['encrypt'] else 'no'}")
        
        return ";".join(connection_parts)
    
    def get_connection_params(self) -> Dict[str, Any]:
        """Get connection parameters as dictionary for other database libraries"""
        db_config = self.get_database_config()
        return {
            'server': db_config.get('server'),
            'database': db_config.get('database'),
            'user': db_config.get('username'),
            'password': db_config.get('password'),
            'port': db_config.get('port', 1433),
            'trusted_connection': db_config.get('trusted_connection', False)
        }

# Singleton instance
config_manager = ConfigManager()