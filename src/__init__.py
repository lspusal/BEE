# -*- coding: utf-8 -*-
"""
BEE Algorithm Package Initialization
===================================

The Bayesian Economic Ensemble (BEE) Algorithm package for economic nowcasting
with uncertainty quantification.

Author: Research Team
Version: 1.0.0
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Research Team"
__email__ = "research@bee-algorithm.org"
__license__ = "MIT"

# Import main classes for easy access
from .bee_algorithm import BEEAlgorithm
from .data_loader import ICTDataLoader
from .evaluation import BenchmarkEvaluator, PerformanceMetrics

# Package metadata
__all__ = [
    "BEEAlgorithm",
    "ICTDataLoader", 
    "BenchmarkEvaluator",
    "PerformanceMetrics"
]

# Version info
VERSION_INFO = (1, 0, 0)

def get_version():
    """Get package version string."""
    return __version__

def get_info():
    """Get package information."""
    return {
        "name": "bee-algorithm",
        "version": __version__,
        "author": __author__,
        "license": __license__,
        "description": "Bayesian Economic Ensemble for ICT Sector Nowcasting",
        "url": "https://github.com/your-username/bee-algorithm"
    }