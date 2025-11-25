"""
Data loading and management module for evaluation.
"""

import requests
import pandas as pd
import json
from pathlib import Path
from typing import Optional, Dict, Any, List
from io import BytesIO
import logging

from .config import DataConfig


logger = logging.getLogger(__name__)


class DataLoader:
    """Class for loading and managing evaluation data."""
    
    def __init__(self, config: DataConfig):
        """
        Initialize data loader.
        
        Args:
            config: Data configuration
        """
        self.config = config
        self._df: Optional[pd.DataFrame] = None
    
    def load_data(self) -> pd.DataFrame:
        """
        Load data from configured source.
        
        Returns:
            DataFrame with loaded data
        
        Raises:
            ValueError: If no data source is configured
            Exception: For errors during loading
        """
        if self._df is not None:
            return self._df
        
        if self.config.local_dataset_path and self.config.local_dataset_path.exists():
            self._df = self._load_local_data()
        elif self.config.dataset_url:
            self._df = self._load_remote_data()
        else:
            raise ValueError("No data source configured or available")
        
        self._validate_data()
        return self._df
    
    def _load_local_data(self) -> pd.DataFrame:
        """Load data from local file."""
        logger.info(f"Loading data from local file: {self.config.local_dataset_path}")
        
        file_path = self.config.local_dataset_path
        
        if file_path.suffix.lower() == '.csv':
            return pd.read_csv(file_path)
        elif file_path.suffix.lower() == '.json':
            return pd.read_json(file_path)
        elif file_path.suffix.lower() in ['.parquet', '.pq']:
            return pd.read_parquet(file_path)
        elif file_path.suffix.lower() in ['.xlsx', '.xls']:
            return pd.read_excel(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    def _load_remote_data(self) -> pd.DataFrame:
        """Load data from remote URL."""
        logger.info(f"Loading data from URL: {self.config.dataset_url}")
        
        try:
            # Special handling for Hugging Face datasets
            if "huggingface.co" in self.config.dataset_url and "/parquet/" in self.config.dataset_url:
                return self._load_huggingface_parquet()
            else:
                # Generic loading
                response = requests.get(self.config.dataset_url)
                response.raise_for_status()
                
                # Try to determine format from content-type or URL
                content_type = response.headers.get('content-type', '')
                
                if 'json' in content_type or self.config.dataset_url.endswith('.json'):
                    data = response.json()
                    return pd.DataFrame(data)
                elif 'csv' in content_type or self.config.dataset_url.endswith('.csv'):
                    return pd.read_csv(BytesIO(response.content))
                elif 'parquet' in content_type or self.config.dataset_url.endswith('.parquet'):
                    return pd.read_parquet(BytesIO(response.content))
                else:
                    # Try JSON as fallback
                    try:
                        data = response.json()
                        return pd.DataFrame(data)
                    except:
                        raise ValueError(f"Cannot determine data format from {self.config.dataset_url}")
        
        except requests.RequestException as e:
            raise Exception(f"Error loading data from {self.config.dataset_url}: {e}")
    
    def _load_huggingface_parquet(self) -> pd.DataFrame:
        """Load data from Hugging Face dataset in parquet format."""
        response = requests.get(self.config.dataset_url)
        response.raise_for_status()
        
        # Parse response to get parquet file URLs
        parquet_urls = json.loads(response.content)
        
        if not parquet_urls:
            raise ValueError("No parquet files found in dataset")
        
        # Load first parquet file (or combine multiple if needed)
        parquet_url = parquet_urls[0]
        parquet_response = requests.get(parquet_url)
        parquet_response.raise_for_status()
        
        return pd.read_parquet(BytesIO(parquet_response.content))
    
    def _validate_data(self):
        """Validate that data has required columns."""
        if self._df is None:
            raise ValueError("No data loaded")
        
        missing_columns = [col for col in self.config.required_columns if col not in self._df.columns]
        
        if missing_columns:
            raise ValueError(f"Missing columns in dataset: {missing_columns}")
        
        logger.info(f"Data validated: {len(self._df)} rows, columns: {list(self._df.columns)}")
    
    def get_sample_data(self, indices: Optional[List[int]] = None) -> pd.DataFrame:
        """
        Return sample data based on specified indices.
        
        Args:
            indices: List of indices to extract. If None, uses config indices.
        
        Returns:
            DataFrame with selected sample
        """
        df = self.load_data()
        
        if indices is None:
            indices = self.config.sample_indices
        
        # Filter only valid indices
        valid_indices = [idx for idx in indices if idx < len(df)]
        
        if len(valid_indices) != len(indices):
            logger.warning(f"Some indices are invalid. Using {len(valid_indices)} out of {len(indices)} indices.")
        
        return df.iloc[valid_indices].copy()
    
    def get_question_data(self, idx: int) -> Dict[str, Any]:
        """
        Get data for a single question.
        
        Args:
            idx: Question index
        
        Returns:
            Dictionary with question data
        """
        df = self.load_data()
        
        if idx >= len(df):
            raise IndexError(f"Index {idx} invalid for dataset with {len(df)} rows")
        
        row = df.iloc[idx]
        
        return {
            "question": row.get("question", ""),
            "lat": row.get("lat", 0.0),
            "lon": row.get("lon", 0.0),
            "theme": row.get("theme", ""),
            "category": row.get("category", ""),
            "idx": idx
        }
    
    def get_data_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics of the dataset.
        
        Returns:
            Dictionary with dataset summary
        """
        df = self.load_data()
        
        return {
            "total_rows": len(df),
            "columns": list(df.columns),
            "sample_size": len(self.config.sample_indices) if self.config.sample_indices else len(df),
            "geographic_bounds": {
                "lat_min": df["lat"].min() if "lat" in df.columns else None,
                "lat_max": df["lat"].max() if "lat" in df.columns else None,
                "lon_min": df["lon"].min() if "lon" in df.columns else None,
                "lon_max": df["lon"].max() if "lon" in df.columns else None
            },
            "themes": df["theme"].unique().tolist() if "theme" in df.columns else [],
            "categories": df["category"].unique().tolist() if "category" in df.columns else []
        }
    
    def export_sample(self, output_path: Path, indices: Optional[List[int]] = None):
        """
        Export a sample of the data.
        
        Args:
            output_path: Path where to save the file
            indices: Indices to export (optional)
        """
        sample_df = self.get_sample_data(indices)
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if output_path.suffix.lower() == '.csv':
            sample_df.to_csv(output_path, index=False)
        elif output_path.suffix.lower() == '.json':
            sample_df.to_json(output_path, orient='records', indent=2)
        elif output_path.suffix.lower() in ['.parquet', '.pq']:
            sample_df.to_parquet(output_path, index=False)
        else:
            raise ValueError(f"Unsupported file format: {output_path.suffix}")
        
        logger.info(f"Sample exported to {output_path}")


def create_default_data_loader() -> DataLoader:
    """Create data loader with default configuration for ClimSight dataset."""
    config = DataConfig(
        dataset_url="https://huggingface.co/api/datasets/CliDyn/ClimSight-GPT4.1-Mini-Climate-Assesments/parquet/default/train",
        sample_indices=list(range(0, 45, 10))
    )
    
    return DataLoader(config)
