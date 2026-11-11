# Health Study Data Analysis

This repository contains the analysis of a health study dataset as part of an individual assignment.

## Project Structure

```
health_study_project/
├── data/
│   └── health_study_dataset.csv
├── del1/
│   └── health_analysis_del1.ipynb
├── del2/
│   └── health_analysis_del2.ipynb
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset Description

The dataset contains health information for 800 participants with the following columns:
- **id**: Participant ID
- **age**: Age in years
- **sex**: Gender (M/F)
- **height**: Height in cm
- **weight**: Weight in kg
- **systolic_bp**: Systolic blood pressure in mmHg
- **cholesterol**: Cholesterol level in mmol/L
- **smoker**: Smoking status (Yes/No)
- **disease**: Disease presence (0/1)

## Requirements

- Python 3.11 (recommended)
- Jupyter Notebook
- Required libraries listed in `requirements.txt`

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd health_study_project
   ```

2. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Del 1 - Basic Analysis and Statistics

Branch: `del1`

This part includes:
- Descriptive statistics (mean, median, min, max)
- Visualizations (histograms, boxplots, bar charts)
- Simulation using numpy.random
- Confidence intervals for systolic blood pressure
- Hypothesis testing (smokers vs non-smokers blood pressure)

## Del 2 - Advanced Analysis and Pipeline

Branch: `del2`

This part includes:
- Structured code with functions and classes
- Linear algebra applications (linear regression, PCA)
- Extended analysis and visualizations
- Comprehensive documentation

## Running the Notebooks

To run the notebooks:
```bash
jupyter notebook
```

Then open the notebook files in your browser and run all cells (Kernel -> Restart & Run All).

## Reproducibility

All notebooks use a fixed random seed (`np.random.seed(42)`) for reproducible results.
