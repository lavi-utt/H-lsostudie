# Health Study Data Analysis - Individuell Uppgift

This repository contains Del 1 and Del 2 of the Health Study individual assignment.

## Overview

This project analyzes a health study dataset containing information about 800 participants, including:
- Age, sex, height, weight
- Systolic blood pressure (systolic_bp)
- Cholesterol levels
- Smoking status (smoker)
- Disease presence (disease)

## Project Structure

```
health_study_project/
├── .gitignore              # Git ignore file
├── README.md               # This file
├── RUN_ANALYSIS.md         # Instructions for running the analysis
├── requirements.txt        # Python dependencies
├── data/
│   └── health_study_dataset.csv  # Dataset (800 participants)
├── del1/                   # Del 1 files
│   └── health_analysis_del1.py   # Basic analysis script
├── del2/                   # Del 2 files
│   └── health_analysis_del2.py   # Classes, regression, PCA, logistic regression
└── output/                 # Generated visualizations (PNG)
```

## Del 1 Requirements

**Del 1 Requirements (G):**
- ✅ Descriptive analysis (mean, median, min, max)
- ✅ 3 different graphs (histogram, boxplot, bar chart)
- ✅ Simulation with numpy.random
- ✅ Confidence interval for systolic_bp
- ✅ Hypothesis testing (smokers vs non-smokers)

**Del 1 Requirements (VG):**
- ✅ Confidence interval with 2 methods (normal approximation + bootstrap)
- ✅ Power analysis simulation
- ✅ Method motivation and documentation

## Del 2 Requirements

**Del 2 Requirements (G):**
- ✅ Structured code with functions and classes (`HealthAnalyzer`)
- ✅ Linear algebra applications (linear regression, PCA)
- ✅ Extended analysis and visualization
- ✅ Documentation with docstrings

**Del 2 Requirements (VG):**
- ✅ Extended class (`AdvancedHealthAnalyzer`) with CI, hypothesis test, simulation, regression and PCA
- ✅ Multiple linear regression
- ✅ Logistic regression for disease prediction with ROC curve
- ✅ Additional visualizations (3D plot, correlation matrix)
- ✅ Method motivation and documentation

## Requirements

- **Python version:** 3.11 or higher (recommended: 3.14.3)
- **Dependencies:** See `requirements.txt`

### Required Libraries
```
numpy==1.26.4
pandas==2.2.2
matplotlib==3.9.2
scipy==1.14.1
scikit-learn==1.5.2
jupyter==1.0.0
ipykernel==6.29.5
seaborn==0.13.2
```

## Quick Start

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd health_study_project
   ```

2. **Create virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run Del 1:**
   ```bash
   python del1/health_analysis_del1.py
   ```

5. **Run Del 2:**
   ```bash
   python del2/health_analysis_del2.py
   ```

## Del 1 Analysis Summary

The Del 1 script (`health_analysis_del1.py`) performs:

1. **Descriptive Statistics**
   - Calculates mean, median, min, max for: age, weight, height, systolic_bp, cholesterol
   
2. **Visualizations**
   - Histogram of systolic blood pressure
   - Boxplot of weight by gender
   - Bar chart of smoking prevalence

3. **Simulation**
   - Simulates 1000 individuals with same disease probability
   - Compares simulated vs actual disease prevalence

4. **Confidence Intervals**
   - Normal approximation for systolic_bp mean
   - Bootstrap method for systolic_bp mean (VG)
   - Comparison of both methods (VG)

5. **Hypothesis Testing**
   - Tests: "Smokers have higher mean blood pressure than non-smokers"
   - Uses t-test
   - Uses permutation test (VG)
   - Power analysis (VG)

6. **Documentation**
   - Method motivation (VG)
   - References to statistical theory

## Del 2 Analysis Summary

The Del 2 script (`health_analysis_del2.py`) extends Del 1 with:

1. **Code Structure**
   - `HealthAnalyzer` class: descriptive statistics and reusable plot methods
   - `AdvancedHealthAnalyzer` class (VG): confidence intervals, t-test, simulation, regression, PCA

2. **Linear Algebra Applications**
   - Simple linear regression: blood pressure from age (+0.54 mmHg per year, R² = 0.37)
   - Multiple linear regression (VG): blood pressure from age, weight and cholesterol (test R² = 0.42)
   - PCA: two components explain 67 % of the variance in the five numeric variables

3. **Extended Analysis**
   - Blood pressure vs age by sex
   - Disease prevalence by sex and smoking status
   - Correlation matrix
   - 3D visualization of age, weight and blood pressure (VG)

4. **Logistic Regression (VG)**
   - Predicts disease from age, weight, blood pressure, cholesterol and smoking
   - Only 5.9 % have the disease, so the model uses a stratified split and `class_weight='balanced'`;
     without this it predicts "no disease" for everyone (high accuracy, zero recall)
   - Result: ROC AUC ≈ 0.49, so the available variables do not predict disease better than chance

5. **Documentation**
   - Docstrings for all classes and methods
   - Method motivation, results and conclusions printed at the end of the script (VG)

## Graphs

### Del 1

| | |
|---|---|
| ![Histogram över blodtryck](output/del1_histogram_blodtryck.png) | ![Boxplot vikt per kön](output/del1_boxplot_vikt_per_kon.png) |
| ![Andel rökare](output/del1_barplot_rokare.png) | ![Simulering sjukdom](output/del1_simulering_sjukdom.png) |
| ![Bootstrap-fördelning](output/del1_bootstrap_forelning.png) | ![Permutationstest](output/del1_permutationstest.png) |
| ![Power-analys](output/del1_power_analys.png) | |

### Del 2

| | |
|---|---|
| ![Histogram kolesterol](output/del2_histogram_kolesterol.png) | ![Blodtryck per rökstatus](output/del2_boxplot_blodtryck_rokare.png) |
| ![Antal per kön](output/del2_barplot_kon.png) | ![Regression ålder-blodtryck](output/del2_regression_age_bp.png) |
| ![PCA](output/del2_pca.png) | ![Blodtryck vs ålder per kön](output/del2_blodtryck_alder_kon.png) |
| ![Sjukdom per kön och rökstatus](output/del2_sjukdom_kon_rok.png) | ![Korrelationsmatris](output/del2_korrelation.png) |
| ![3D-visualisering](output/del2_3d_visualisering.png) | ![ROC-kurva](output/del2_roc_kurva.png) |

## Key Features

### Reproducibility
- Fixed random seed: `np.random.seed(42)`
- Relative file paths: `../data/health_study_dataset.csv`
- All graphs saved to `output/` directory

### Data Integrity
- Original dataset preserved in `data/` directory
- No modifications to source data
- All calculations performed on raw data

### Quality Assurance
- All code tested and verified

## Grading Criteria

### Godkänt (G)
- ✅ All Del 1 and Del 2 requirements met
- ✅ Code runs without errors
- ✅ Proper use of Python libraries

### Väl Godkänt (VG)
- ✅ All G requirements
- ✅ Additional methods (bootstrap, permutation test)
- ✅ Power analysis
- ✅ Extended class, multiple regression, logistic regression, 3D plot
- ✅ Method motivation and documentation

## Submission

To submit your work:

1. Make sure your GitHub repository is **public**
2. Test that the script runs successfully
3. Submit the GitHub repository URL

## Notes

- The `.venv` directory is excluded via `.gitignore`
- The generated graphs in `output/` are included in the repository
- All Python scripts use UTF-8 encoding
- All visualizations are saved as PNG files

## Contact

For questions or issues, please refer to the assignment instructions or contact your instructor.

---

**Project created:** November 2026  
**Python version:** 3.14.3  
**Author:** lavi-utt
