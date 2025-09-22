# ICT Sector Nowcasting - Data Sources

This directory contains the datasets used for training and evaluating the BEE algorithm.

## Data Sources

### 1. CNMC Telecommunications Data (`cnmc_telecomunicaciones_trimestral.csv`)
- **Source**: National Markets and Competition Commission (CNMC), Spain
- **Frequency**: Quarterly
- **Period**: 2019Q1 - 2024Q2
- **Description**: Official telecommunications sector revenue and operational metrics
- **Key Variables**:
  - ICT Revenue (Quarterly, Million €)
  - Mobile Lines (Millions)
  - Revenue per Line (€)

### 2. Google Trends Data (`google_trends_spain_ict.csv`)
- **Source**: Google Trends API
- **Frequency**: Monthly
- **Period**: 2019-01 to 2024-06
- **Description**: Search interest indices for ICT-related terms in Spain
- **Key Variables**:
  - Technology searches (Index 0-100)
  - Software searches (Index 0-100)
  - Telecommunications searches (Index 0-100)

### 3. INE ICT Sector Data (`ine_sector_ict_spain.csv`)
- **Source**: National Statistics Institute (INE), Spain
- **Frequency**: Annual
- **Period**: 2019-2023
- **Description**: Official statistics on ICT sector employment and business turnover
- **Key Variables**:
  - ICT Sector Employment (Thousands)
  - ICT Business Turnover (Billion €)

### 4. OECD STAN Database (`oecd_stan_spain_ict.csv`)
- **Source**: OECD STAN Database
- **Frequency**: Annual
- **Period**: 2019-2023
- **Description**: ICT sector value added in USD for international comparison
- **Key Variables**:
  - ICT Value Added (Billion USD)

## Data Processing

The raw data undergoes the following preprocessing steps:

1. **Temporal Alignment**: All datasets are aligned to quarterly frequency
2. **Feature Engineering**: Growth rates, seasonal indicators, and autoregressive terms are created
3. **Missing Value Handling**: Forward fill and interpolation methods are applied
4. **Normalization**: Features are standardized for machine learning algorithms

## Usage

Load data using the provided data loader:

```python
from src.data_loader import ICTDataLoader

# Initialize loader
loader = ICTDataLoader("data/")

# Create model-ready features
X, y, feature_names = loader.create_model_features()
```

## Data Quality Notes

- CNMC data is the primary target variable (ICT revenue)
- Google Trends data provides high-frequency leading indicators
- INE and OECD data provide additional context and validation
- All data sources are official and publicly available
- Synthetic data is generated for demonstration when files are missing

## Licensing and Attribution

- CNMC data: Public domain (Spanish regulatory data)
- Google Trends: Subject to Google Terms of Service
- INE data: Public domain (Spanish official statistics)
- OECD data: Subject to OECD Terms and Conditions

Please cite original data sources when using this dataset in research publications.