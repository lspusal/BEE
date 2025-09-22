"""
Data Loading and Preprocessing Utilities
========================================

This module provides utilities for loading and preprocessing ICT sector data
used by the BEE algorithm.

Author: Research Team
License: MIT
Version: 1.0.0
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ICTDataLoader:
    """
    Data loader for ICT sector nowcasting datasets.
    
    This class handles loading, preprocessing, and feature engineering
    for multiple data sources used in ICT sector nowcasting.
    """
    
    def __init__(self, data_dir: str = "data/"):
        """
        Initialize the data loader.
        
        Args:
            data_dir (str): Path to data directory
        """
        self.data_dir = Path(data_dir)
        self.raw_data = {}
        self.processed_data = None
        
    def load_cnmc_data(self, filename: str = "cnmc_telecomunicaciones_trimestral.csv") -> pd.DataFrame:
        """
        Load CNMC telecommunications quarterly data.
        
        Args:
            filename (str): CNMC data filename
            
        Returns:
            pd.DataFrame: CNMC quarterly data
        """
        filepath = self.data_dir / filename
        
        if not filepath.exists():
            logger.warning(f"CNMC data file not found: {filepath}")
            return self._generate_synthetic_cnmc_data()
        
        try:
            data = pd.read_csv(filepath)
            data['period'] = pd.to_datetime(data['period'])
            logger.info(f"Loaded CNMC data: {len(data)} records")
            return data
        except Exception as e:
            logger.error(f"Error loading CNMC data: {e}")
            return self._generate_synthetic_cnmc_data()
    
    def load_google_trends_data(self, filename: str = "google_trends_spain_ict.csv") -> pd.DataFrame:
        """
        Load Google Trends data for ICT-related searches.
        
        Args:
            filename (str): Google Trends data filename
            
        Returns:
            pd.DataFrame: Google Trends monthly data
        """
        filepath = self.data_dir / filename
        
        if not filepath.exists():
            logger.warning(f"Google Trends data file not found: {filepath}")
            return self._generate_synthetic_trends_data()
        
        try:
            data = pd.read_csv(filepath)
            data['date'] = pd.to_datetime(data['date'])
            logger.info(f"Loaded Google Trends data: {len(data)} records")
            return data
        except Exception as e:
            logger.error(f"Error loading Google Trends data: {e}")
            return self._generate_synthetic_trends_data()
    
    def load_ine_data(self, filename: str = "ine_sector_ict_spain.csv") -> pd.DataFrame:
        """
        Load INE (Spanish Statistics Institute) ICT sector data.
        
        Args:
            filename (str): INE data filename
            
        Returns:
            pd.DataFrame: INE annual data
        """
        filepath = self.data_dir / filename
        
        if not filepath.exists():
            logger.warning(f"INE data file not found: {filepath}")
            return self._generate_synthetic_ine_data()
        
        try:
            data = pd.read_csv(filepath)
            data['year'] = pd.to_datetime(data['year'], format='%Y')
            logger.info(f"Loaded INE data: {len(data)} records")
            return data
        except Exception as e:
            logger.error(f"Error loading INE data: {e}")
            return self._generate_synthetic_ine_data()
    
    def load_oecd_data(self, filename: str = "oecd_stan_spain_ict.csv") -> pd.DataFrame:
        """
        Load OECD STAN database ICT sector data.
        
        Args:
            filename (str): OECD data filename
            
        Returns:
            pd.DataFrame: OECD annual data
        """
        filepath = self.data_dir / filename
        
        if not filepath.exists():
            logger.warning(f"OECD data file not found: {filepath}")
            return self._generate_synthetic_oecd_data()
        
        try:
            data = pd.read_csv(filepath)
            data['year'] = pd.to_datetime(data['year'], format='%Y')
            logger.info(f"Loaded OECD data: {len(data)} records")
            return data
        except Exception as e:
            logger.error(f"Error loading OECD data: {e}")
            return self._generate_synthetic_oecd_data()
    
    def _generate_synthetic_cnmc_data(self) -> pd.DataFrame:
        """Generate synthetic CNMC data for demonstration."""
        np.random.seed(42)
        
        # Generate quarterly data from 2019Q1 to 2024Q2
        dates = pd.date_range('2019-01-01', '2024-06-30', freq='Q')
        n_periods = len(dates)
        
        # Base ICT revenue with trend and seasonality
        base_revenue = 10000 + 100 * np.arange(n_periods)  # Growing trend
        seasonal = 200 * np.sin(2 * np.pi * np.arange(n_periods) / 4)  # Quarterly seasonality
        noise = np.random.normal(0, 150, n_periods)
        
        data = pd.DataFrame({
            'period': dates,
            'ict_revenue': base_revenue + seasonal + noise,
            'mobile_lines': 55000 + 1000 * np.random.randn(n_periods),
            'revenue_per_line': 180 + 5 * np.random.randn(n_periods)
        })
        
        logger.info("Generated synthetic CNMC data for demonstration")
        return data
    
    def _generate_synthetic_trends_data(self) -> pd.DataFrame:
        """Generate synthetic Google Trends data."""
        np.random.seed(42)
        
        # Generate monthly data
        dates = pd.date_range('2019-01-01', '2024-06-30', freq='M')
        n_periods = len(dates)
        
        data = pd.DataFrame({
            'date': dates,
            'tecnologia': 65 + 10 * np.random.randn(n_periods),
            'software': 70 + 12 * np.random.randn(n_periods),
            'telecomunicaciones': 60 + 15 * np.random.randn(n_periods)
        })
        
        # Ensure values are between 0 and 100
        for col in ['tecnologia', 'software', 'telecomunicaciones']:
            data[col] = np.clip(data[col], 0, 100)
        
        logger.info("Generated synthetic Google Trends data for demonstration")
        return data
    
    def _generate_synthetic_ine_data(self) -> pd.DataFrame:
        """Generate synthetic INE data."""
        np.random.seed(42)
        
        years = pd.date_range('2019-01-01', '2024-01-01', freq='Y')
        n_years = len(years)
        
        data = pd.DataFrame({
            'year': years,
            'ict_employment': 470 + 20 * np.random.randn(n_years),
            'ict_turnover': 45 + 3 * np.random.randn(n_years)
        })
        
        logger.info("Generated synthetic INE data for demonstration")
        return data
    
    def _generate_synthetic_oecd_data(self) -> pd.DataFrame:
        """Generate synthetic OECD data."""
        np.random.seed(42)
        
        years = pd.date_range('2019-01-01', '2024-01-01', freq='Y')
        n_years = len(years)
        
        data = pd.DataFrame({
            'year': years,
            'ict_value_added_usd': 22000 + 2000 * np.random.randn(n_years)
        })
        
        logger.info("Generated synthetic OECD data for demonstration")
        return data
    
    def create_model_features(self) -> Tuple[np.ndarray, np.ndarray, list]:
        """
        Create feature matrix and target vector for modeling.
        
        Returns:
            Tuple[np.ndarray, np.ndarray, list]: Features, target, feature names
        """
        # Load all data sources
        cnmc_data = self.load_cnmc_data()
        trends_data = self.load_google_trends_data()
        ine_data = self.load_ine_data()
        oecd_data = self.load_oecd_data()
        
        # Process quarterly data as base
        quarterly_data = cnmc_data.copy()
        quarterly_data = quarterly_data.sort_values('period')
        
        # Create features
        features = []
        feature_names = []
        
        # 1. ICT Revenue growth features
        quarterly_data['ict_revenue_growth'] = quarterly_data['ict_revenue'].pct_change()
        quarterly_data['ict_revenue_growth_yoy'] = quarterly_data['ict_revenue'].pct_change(4)
        
        features.extend(['ict_revenue_growth', 'ict_revenue_growth_yoy'])
        feature_names.extend(['ICT Revenue Growth (QoQ)', 'ICT Revenue Growth (YoY)'])
        
        # 2. Mobile lines features
        quarterly_data['mobile_lines_growth'] = quarterly_data['mobile_lines'].pct_change()
        quarterly_data['revenue_per_line_growth'] = quarterly_data['revenue_per_line'].pct_change()
        
        features.extend(['mobile_lines_growth', 'revenue_per_line_growth'])
        feature_names.extend(['Mobile Lines Growth', 'Revenue per Line Growth'])
        
        # 3. Aggregate Google Trends to quarterly
        trends_quarterly = self._aggregate_trends_to_quarterly(trends_data)
        quarterly_data = quarterly_data.merge(trends_quarterly, 
                                           left_on='period', right_on='quarter', how='left')
        
        trend_features = ['tecnologia_avg', 'software_avg', 'telecomunicaciones_avg']
        features.extend(trend_features)
        feature_names.extend(['Google Trends: Technology', 'Google Trends: Software', 
                            'Google Trends: Telecom'])
        
        # 4. Seasonal features
        quarterly_data['quarter'] = quarterly_data['period'].dt.quarter
        for q in [1, 2, 3, 4]:
            quarterly_data[f'season_q{q}'] = (quarterly_data['quarter'] == q).astype(int)
            features.append(f'season_q{q}')
            feature_names.append(f'Season Q{q}')
        
        # 5. Autoregressive features
        quarterly_data['ict_revenue_lag1'] = quarterly_data['ict_revenue'].shift(1)
        quarterly_data['ict_revenue_lag2'] = quarterly_data['ict_revenue'].shift(2)
        
        features.extend(['ict_revenue_lag1', 'ict_revenue_lag2'])
        feature_names.extend(['ICT Revenue Lag 1', 'ICT Revenue Lag 2'])
        
        # 6. Volatility features
        quarterly_data['ict_revenue_volatility'] = quarterly_data['ict_revenue'].rolling(4).std()
        features.append('ict_revenue_volatility')
        feature_names.append('ICT Revenue Volatility')
        
        # Create final dataset
        final_data = quarterly_data[['period', 'ict_revenue'] + features].dropna()
        
        # Prepare arrays
        X = final_data[features].values
        y = final_data['ict_revenue'].values
        
        logger.info(f"Created feature matrix: {X.shape[0]} samples, {X.shape[1]} features")
        
        return X, y, feature_names
    
    def _aggregate_trends_to_quarterly(self, trends_data: pd.DataFrame) -> pd.DataFrame:
        """Aggregate monthly Google Trends data to quarterly."""
        trends_data['quarter'] = trends_data['date'].dt.to_period('Q').dt.start_time
        
        quarterly_trends = trends_data.groupby('quarter').agg({
            'tecnologia': 'mean',
            'software': 'mean',
            'telecomunicaciones': 'mean'
        }).reset_index()
        
        quarterly_trends.columns = ['quarter', 'tecnologia_avg', 'software_avg', 'telecomunicaciones_avg']
        
        return quarterly_trends
    
    def save_processed_data(self, X: np.ndarray, y: np.ndarray, 
                          feature_names: list, filename: str = "processed_data.csv"):
        """
        Save processed data to CSV file.
        
        Args:
            X (np.ndarray): Feature matrix
            y (np.ndarray): Target vector
            feature_names (list): Feature names
            filename (str): Output filename
        """
        # Create DataFrame
        data = pd.DataFrame(X, columns=feature_names)
        data['target'] = y
        
        # Save
        output_path = self.data_dir / filename
        data.to_csv(output_path, index=False)
        logger.info(f"Processed data saved to {output_path}")


def create_data_summary(X: np.ndarray, y: np.ndarray, feature_names: list) -> Dict:
    """
    Create a summary of the dataset.
    
    Args:
        X (np.ndarray): Feature matrix
        y (np.ndarray): Target vector
        feature_names (list): Feature names
        
    Returns:
        Dict: Dataset summary
    """
    return {
        'n_samples': X.shape[0],
        'n_features': X.shape[1],
        'target_mean': float(np.mean(y)),
        'target_std': float(np.std(y)),
        'target_min': float(np.min(y)),
        'target_max': float(np.max(y)),
        'feature_names': feature_names,
        'missing_values': int(np.sum(np.isnan(X))),
        'data_period': "2019Q1-2024Q2 (synthetic data for demonstration)"
    }


if __name__ == "__main__":
    # Demonstration of data loading
    print("ICT Data Loader - Demonstration")
    print("=" * 40)
    
    # Initialize loader
    loader = ICTDataLoader("../data/")
    
    # Create features
    X, y, feature_names = loader.create_model_features()
    
    # Print summary
    summary = create_data_summary(X, y, feature_names)
    print(f"Dataset Summary:")
    print(f"Samples: {summary['n_samples']}")
    print(f"Features: {summary['n_features']}")
    print(f"Target Mean: {summary['target_mean']:.2f}")
    print(f"Target Std: {summary['target_std']:.2f}")
    print(f"Period: {summary['data_period']}")
    
    print(f"\nFeature Names:")
    for i, name in enumerate(feature_names):
        print(f"  {i+1:2d}. {name}")