"""
Evaluation and Benchmarking Utilities
=====================================

This module provides comprehensive evaluation tools for comparing the BEE algorithm
against benchmark methods, including statistical significance testing and visualization.

Author: Research Team
License: MIT
Version: 1.0.0
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge, HuberRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from scipy import stats
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


class BenchmarkEvaluator:
    """
    Comprehensive evaluation framework for comparing forecasting algorithms.
    
    This class provides tools for rigorous performance comparison, statistical
    significance testing, and visualization of results.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the benchmark evaluator.
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        self.results = {}
        self.benchmark_algorithms = self._create_benchmark_algorithms()
    
    def _create_benchmark_algorithms(self) -> Dict:
        """Create dictionary of benchmark algorithms."""
        return {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0, random_state=self.random_state),
            'Lasso Regression': Lasso(alpha=0.1, max_iter=2000, random_state=self.random_state),
            'Elastic Net': ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=2000, random_state=self.random_state),
            'Bayesian Ridge': BayesianRidge(),
            'Huber Regressor': HuberRegressor(epsilon=1.35, max_iter=1000),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=self.random_state),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=self.random_state),
            'SVR': SVR(kernel='rbf', C=1.0, epsilon=0.1),
            'K-Nearest Neighbors': KNeighborsRegressor(n_neighbors=5)
        }
    
    def evaluate_algorithm(self, algorithm, X: np.ndarray, y: np.ndarray, 
                          algorithm_name: str, n_splits: int = 5) -> Dict:
        """
        Evaluate a single algorithm using time series cross-validation.
        
        Args:
            algorithm: Fitted algorithm object
            X (np.ndarray): Feature matrix
            y (np.ndarray): Target vector
            algorithm_name (str): Name of the algorithm
            n_splits (int): Number of cross-validation splits
            
        Returns:
            Dict: Evaluation results
        """
        tscv = TimeSeriesSplit(n_splits=n_splits)
        
        cv_rmse = []
        cv_r2 = []
        cv_mape = []
        predictions_all = []
        actuals_all = []
        
        for train_idx, test_idx in tscv.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            try:
                # Fit and predict
                algorithm.fit(X_train, y_train)
                
                # Handle BEE algorithm with uncertainty
                if hasattr(algorithm, 'predict') and algorithm_name == 'BEE Algorithm':
                    y_pred, uncertainty = algorithm.predict(X_test)
                else:
                    y_pred = algorithm.predict(X_test)
                    uncertainty = None
                
                # Calculate metrics
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                r2 = r2_score(y_test, y_pred)
                mape = mean_absolute_percentage_error(y_test, y_pred)
                
                cv_rmse.append(rmse)
                cv_r2.append(r2)
                cv_mape.append(mape)
                
                predictions_all.extend(y_pred)
                actuals_all.extend(y_test)
                
            except Exception as e:
                print(f"Error evaluating {algorithm_name}: {e}")
                continue
        
        if not cv_rmse:  # No successful evaluations
            return {
                'algorithm': algorithm_name,
                'cv_rmse_mean': np.inf,
                'cv_rmse_std': 0,
                'cv_r2_mean': -np.inf,
                'cv_r2_std': 0,
                'cv_mape_mean': np.inf,
                'cv_mape_std': 0,
                'successful_folds': 0
            }
        
        return {
            'algorithm': algorithm_name,
            'cv_rmse_mean': np.mean(cv_rmse),
            'cv_rmse_std': np.std(cv_rmse),
            'cv_r2_mean': np.mean(cv_r2),
            'cv_r2_std': np.std(cv_r2),
            'cv_mape_mean': np.mean(cv_mape),
            'cv_mape_std': np.std(cv_mape),
            'successful_folds': len(cv_rmse),
            'predictions': predictions_all,
            'actuals': actuals_all
        }
    
    def run_comprehensive_benchmark(self, bee_algorithm, X: np.ndarray, y: np.ndarray,
                                  n_splits: int = 5) -> pd.DataFrame:
        """
        Run comprehensive benchmark comparison.
        
        Args:
            bee_algorithm: Fitted BEE algorithm
            X (np.ndarray): Feature matrix
            y (np.ndarray): Target vector
            n_splits (int): Number of cross-validation splits
            
        Returns:
            pd.DataFrame: Benchmark results
        """
        print("Running comprehensive benchmark evaluation...")
        
        results = []
        
        # Evaluate BEE algorithm
        bee_results = self.evaluate_algorithm(bee_algorithm, X, y, 'BEE Algorithm', n_splits)
        results.append(bee_results)
        
        # Evaluate benchmark algorithms
        for name, algorithm in self.benchmark_algorithms.items():
            print(f"Evaluating {name}...")
            algo_results = self.evaluate_algorithm(algorithm, X, y, name, n_splits)
            results.append(algo_results)
        
        # Create results DataFrame
        results_df = pd.DataFrame(results)
        
        # Rank algorithms by RMSE
        results_df = results_df.sort_values('cv_rmse_mean')
        results_df['rank'] = range(1, len(results_df) + 1)
        
        # Store results
        self.results = results_df
        
        return results_df
    
    def statistical_significance_test(self, algorithm1_preds: List, algorithm1_actuals: List,
                                    algorithm2_preds: List, algorithm2_actuals: List) -> Dict:
        """
        Perform Diebold-Mariano test for forecast accuracy.
        
        Args:
            algorithm1_preds (List): Predictions from algorithm 1
            algorithm1_actuals (List): Actual values for algorithm 1
            algorithm2_preds (List): Predictions from algorithm 2
            algorithm2_actuals (List): Actual values for algorithm 2
            
        Returns:
            Dict: Test results
        """
        # Calculate squared errors
        errors1 = np.array([(a - p)**2 for a, p in zip(algorithm1_actuals, algorithm1_preds)])
        errors2 = np.array([(a - p)**2 for a, p in zip(algorithm2_actuals, algorithm2_preds)])
        
        # Ensure same length
        min_len = min(len(errors1), len(errors2))
        errors1 = errors1[:min_len]
        errors2 = errors2[:min_len]
        
        # Calculate loss differential
        d = errors1 - errors2
        
        # Mean and variance of loss differential
        d_mean = np.mean(d)
        d_var = np.var(d, ddof=1)
        
        if d_var == 0:
            return {'statistic': 0, 'p_value': 1.0, 'significant': False}
        
        # DM statistic
        dm_stat = d_mean / np.sqrt(d_var / len(d))
        
        # P-value (two-tailed test)
        p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
        
        return {
            'statistic': dm_stat,
            'p_value': p_value,
            'significant': p_value < 0.05
        }
    
    def create_performance_visualization(self, results_df: pd.DataFrame, 
                                       save_path: Optional[str] = None) -> None:
        """
        Create comprehensive performance visualization.
        
        Args:
            results_df (pd.DataFrame): Benchmark results
            save_path (str, optional): Path to save the plot
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Sort by performance for better visualization
        plot_data = results_df.sort_values('cv_rmse_mean')
        
        # 1. RMSE Comparison
        bars1 = ax1.barh(plot_data['algorithm'], plot_data['cv_rmse_mean'])
        ax1.set_xlabel('RMSE (€M)')
        ax1.set_title('Root Mean Square Error Comparison')
        ax1.grid(True, alpha=0.3)
        
        # Highlight BEE algorithm
        bee_idx = plot_data['algorithm'] == 'BEE Algorithm'
        if bee_idx.any():
            bars1[bee_idx.argmax()].set_color('red')
            bars1[bee_idx.argmax()].set_alpha(0.8)
        
        # 2. R² Comparison
        bars2 = ax2.barh(plot_data['algorithm'], plot_data['cv_r2_mean'])
        ax2.set_xlabel('R² Score')
        ax2.set_title('Coefficient of Determination Comparison')
        ax2.grid(True, alpha=0.3)
        
        # Highlight BEE algorithm
        if bee_idx.any():
            bars2[bee_idx.argmax()].set_color('red')
            bars2[bee_idx.argmax()].set_alpha(0.8)
        
        # 3. MAPE Comparison
        bars3 = ax3.barh(plot_data['algorithm'], plot_data['cv_mape_mean'] * 100)
        ax3.set_xlabel('MAPE (%)')
        ax3.set_title('Mean Absolute Percentage Error Comparison')
        ax3.grid(True, alpha=0.3)
        
        # Highlight BEE algorithm
        if bee_idx.any():
            bars3[bee_idx.argmax()].set_color('red')
            bars3[bee_idx.argmax()].set_alpha(0.8)
        
        # 4. Performance Ranking
        ranking_data = plot_data[['algorithm', 'rank', 'cv_rmse_mean']].head(10)
        bars4 = ax4.bar(range(len(ranking_data)), ranking_data['cv_rmse_mean'])
        ax4.set_xlabel('Algorithm Rank')
        ax4.set_ylabel('RMSE (€M)')
        ax4.set_title('Top 10 Algorithm Rankings')
        ax4.set_xticks(range(len(ranking_data)))
        ax4.set_xticklabels([f"#{r}" for r in ranking_data['rank']], rotation=0)
        ax4.grid(True, alpha=0.3)
        
        # Highlight BEE algorithm in ranking
        bee_rank_idx = ranking_data['algorithm'] == 'BEE Algorithm'
        if bee_rank_idx.any():
            bars4[bee_rank_idx.argmax()].set_color('red')
            bars4[bee_rank_idx.argmax()].set_alpha(0.8)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        plt.show()
    
    def generate_performance_report(self, results_df: pd.DataFrame) -> str:
        """
        Generate a comprehensive performance report.
        
        Args:
            results_df (pd.DataFrame): Benchmark results
            
        Returns:
            str: Performance report
        """
        report = []
        report.append("BEE ALGORITHM PERFORMANCE REPORT")
        report.append("=" * 50)
        
        # Overall rankings
        bee_row = results_df[results_df['algorithm'] == 'BEE Algorithm']
        if not bee_row.empty:
            bee_rank = bee_row.iloc[0]['rank']
            bee_rmse = bee_row.iloc[0]['cv_rmse_mean']
            bee_r2 = bee_row.iloc[0]['cv_r2_mean']
            bee_mape = bee_row.iloc[0]['cv_mape_mean']
            
            report.append(f"\nBEE Algorithm Performance:")
            report.append(f"  Rank: #{bee_rank} out of {len(results_df)} algorithms")
            report.append(f"  RMSE: {bee_rmse:.2f} €M")
            report.append(f"  R²: {bee_r2:.4f}")
            report.append(f"  MAPE: {bee_mape*100:.2f}%")
            
            # Comparison with best non-BEE algorithm
            non_bee = results_df[results_df['algorithm'] != 'BEE Algorithm']
            if not non_bee.empty:
                best_other = non_bee.iloc[0]
                improvement = ((best_other['cv_rmse_mean'] - bee_rmse) / best_other['cv_rmse_mean']) * 100
                
                report.append(f"\nComparison with best benchmark ({best_other['algorithm']}):")
                report.append(f"  RMSE improvement: {improvement:.1f}%")
                report.append(f"  R² improvement: {(bee_r2 - best_other['cv_r2_mean']):.4f}")
        
        # Top 5 algorithms
        report.append(f"\nTop 5 Algorithm Rankings:")
        for i, row in results_df.head(5).iterrows():
            status = " (BEE)" if row['algorithm'] == 'BEE Algorithm' else ""
            report.append(f"  #{row['rank']}. {row['algorithm']}{status}")
            report.append(f"      RMSE: {row['cv_rmse_mean']:.2f}, R²: {row['cv_r2_mean']:.4f}")
        
        # Performance statistics
        report.append(f"\nPerformance Statistics:")
        report.append(f"  Mean RMSE across all algorithms: {results_df['cv_rmse_mean'].mean():.2f}")
        report.append(f"  Std RMSE across all algorithms: {results_df['cv_rmse_mean'].std():.2f}")
        report.append(f"  Best RMSE: {results_df['cv_rmse_mean'].min():.2f}")
        report.append(f"  Worst RMSE: {results_df['cv_rmse_mean'].max():.2f}")
        
        return "\n".join(report)


class PerformanceMetrics:
    """Static methods for calculating performance metrics."""
    
    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        Calculate comprehensive performance metrics.
        
        Args:
            y_true (np.ndarray): True values
            y_pred (np.ndarray): Predicted values
            
        Returns:
            Dict: Performance metrics
        """
        return {
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': np.mean(np.abs(y_true - y_pred)),
            'mape': mean_absolute_percentage_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'correlation': np.corrcoef(y_true, y_pred)[0, 1],
            'max_error': np.max(np.abs(y_true - y_pred)),
            'mean_prediction': np.mean(y_pred),
            'std_prediction': np.std(y_pred)
        }
    
    @staticmethod
    def create_residual_analysis(y_true: np.ndarray, y_pred: np.ndarray, 
                               save_path: Optional[str] = None) -> None:
        """
        Create residual analysis plots.
        
        Args:
            y_true (np.ndarray): True values
            y_pred (np.ndarray): Predicted values
            save_path (str, optional): Path to save the plot
        """
        residuals = y_true - y_pred
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        
        # 1. Actual vs Predicted
        ax1.scatter(y_true, y_pred, alpha=0.6)
        ax1.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
        ax1.set_xlabel('Actual Values')
        ax1.set_ylabel('Predicted Values')
        ax1.set_title('Actual vs Predicted')
        ax1.grid(True, alpha=0.3)
        
        # 2. Residuals vs Fitted
        ax2.scatter(y_pred, residuals, alpha=0.6)
        ax2.axhline(y=0, color='r', linestyle='--')
        ax2.set_xlabel('Fitted Values')
        ax2.set_ylabel('Residuals')
        ax2.set_title('Residuals vs Fitted')
        ax2.grid(True, alpha=0.3)
        
        # 3. Residual Distribution
        ax3.hist(residuals, bins=20, alpha=0.7, edgecolor='black')
        ax3.set_xlabel('Residuals')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Residual Distribution')
        ax3.grid(True, alpha=0.3)
        
        # 4. Q-Q Plot
        stats.probplot(residuals, dist="norm", plot=ax4)
        ax4.set_title('Q-Q Plot (Normal Distribution)')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Residual analysis saved to {save_path}")
        
        plt.show()


if __name__ == "__main__":
    # Demonstration of evaluation utilities
    print("Evaluation Utilities - Demonstration")
    print("=" * 45)
    
    # Generate sample data
    np.random.seed(42)
    n_samples = 50
    X = np.random.randn(n_samples, 10)
    y = np.random.randn(n_samples) * 1000 + 10000
    
    # Create mock BEE algorithm results
    y_pred = y + np.random.normal(0, 100, n_samples)
    
    # Calculate metrics
    metrics = PerformanceMetrics.calculate_metrics(y, y_pred)
    print("Sample Performance Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric.upper()}: {value:.4f}")
    
    # Create residual analysis
    print("\nGenerating residual analysis plots...")
    PerformanceMetrics.create_residual_analysis(y, y_pred)