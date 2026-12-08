"""
Del 2: Fördjupning och pipeline
Individuell uppgift – Hälsostudie

Denna script utför avancerad analys av hälsostudiedata inklusive:
- Strukturering av kod i funktioner och klasser
- Linjär algebra tillämpningar (regression, PCA)
- Utökad analys och visualisering
- Komplett dokumentation

Författare: lavi-utt
Datum: 2026
Python version: 3.14.3
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
import matplotlib.patches as mpatches

# Sätt seed för reproducerbarhet
np.random.seed(42)

# Kör relativt scriptets mapp så att ../data och ../output alltid hittas
os.chdir(Path(__file__).resolve().parent)

# Läs in datasetet
file_path = '../data/health_study_dataset.csv'
df = pd.read_csv(file_path)

print("=" * 80)
print("DEL 2: FÖRDJUPNING OCH PIPELINE")
print("=" * 80)

# ============================================================================
# 1. STRUKTURERA KODEN (G)
# ============================================================================
print("\n" + "=" * 80)
print("1. STRUKTURERA KODEN (G)")
print("=" * 80)

class HealthAnalyzer:
    """
    En klass för hälsoanalys som hanterar grundläggande statistik och visualisering.
    
    Attrs:
        df (pd.DataFrame): Datasetet med hälsodata
    """
    
    def __init__(self, df):
        """
        Initierar HealthAnalyzer med ett dataset.
        
        Args:
            df (pd.DataFrame): Dataset med hälsodata
        """  
        self.df = df
    
    def descriptive_stats(self, columns):
        """
        Beräknar beskrivande statistik för angivna kolumner.
        
        Args:
            columns (list): Lista av kolumnnamn att analysera
            
        Returns:
            pd.DataFrame: DataFrame med medel, median, min, max för varje kolumn
        """
        return self.df[columns].agg(['mean', 'median', 'min', 'max'])
    
    def plot_histogram(self, column, bins=30, color='skyblue', title=None, xlabel=None, ylabel='Frekvens', save_path=None):
        """
        Skapar ett histogram för en given kolumn.
        
        Args:
            column (str): Kolumnnamn att plotta
            bins (int): Antal binar
            color (str): Färg på histogrammet
            title (str): Titel på grafen
            xlabel (str): Etikett på x-axeln
            ylabel (str): Etikett på y-axeln
            save_path (str): Sökväg för att spara grafen
        """
        plt.figure(figsize=(10, 6))
        plt.hist(self.df[column], bins=bins, edgecolor='black', alpha=0.7, color=color)
        if title:
            plt.title(title)
        if xlabel:
            plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.grid(True, alpha=0.3)
        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()
    
    def plot_boxplot(self, x_col, y_col, palette='pastel', title=None, xlabel=None, ylabel=None, save_path=None):
        """
        Skapar ett boxplot för en numerisk variabel grupperad av en kategorial variabel.
        
        Args:
            x_col (str): Kategorial kolumn för x-axeln
            y_col (str): Numerisk kolumn för y-axeln
            palette (str): Färgschema
            title (str): Titel på grafen
            xlabel (str): Etikett på x-axeln
            ylabel (str): Etikett på y-axeln
            save_path (str): Sökväg för att spara grafen
        """
        plt.figure(figsize=(10, 6))
        sns.boxplot(x=x_col, y=y_col, hue=x_col, data=self.df, palette=palette, legend=False)
        if title:
            plt.title(title)
        if xlabel:
            plt.xlabel(xlabel)
        if ylabel:
            plt.ylabel(ylabel)
        plt.grid(True, alpha=0.3)
        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()
    
    def plot_bar(self, column, title=None, xlabel=None, ylabel='Antal', save_path=None):
        """
        Skapar ett stapeldiagram för en kategorial variabel.
        
        Args:
            column (str): Kolumnnamn att plotta
            title (str): Titel på grafen
            xlabel (str): Etikett på x-axeln
            ylabel (str): Etikett på y-axeln
            save_path (str): Sökväg för att spara grafen
        """
        plt.figure(figsize=(8, 6))
        counts = self.df[column].value_counts()
        bars = plt.bar(counts.index, counts.values, alpha=0.8, edgecolor='black')
        if title:
            plt.title(title)
        if xlabel:
            plt.xlabel(xlabel)
        if ylabel:
            plt.ylabel(ylabel)
        plt.grid(True, alpha=0.3, axis='y')
        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()

# Skapa en instans av HealthAnalyzer
print("\nTestar HealthAnalyzer-klass:")
analyzer = HealthAnalyzer(df)

# Test: Beskrivande statistik
stats_columns = ['age', 'weight', 'height', 'systolic_bp', 'cholesterol']
descriptive_stats = analyzer.descriptive_stats(stats_columns)
print("\nBeskrivande statistik:")
print(descriptive_stats)

# Test: Visualiseringsmetoderna
analyzer.plot_histogram('cholesterol', title='Histogram över kolesterol', xlabel='Kolesterol (mmol/L)',
                        save_path='../output/del2_histogram_kolesterol.png')
print("Sparad som: ../output/del2_histogram_kolesterol.png")
analyzer.plot_boxplot('smoker', 'systolic_bp', title='Blodtryck per rökstatus', xlabel='Röker',
                      ylabel='Systoliskt blodtryck (mmHg)', save_path='../output/del2_boxplot_blodtryck_rokare.png')
print("Sparad som: ../output/del2_boxplot_blodtryck_rokare.png")
analyzer.plot_bar('sex', title='Antal deltagare per kön', xlabel='Kön',
                  save_path='../output/del2_barplot_kon.png')
print("Sparad som: ../output/del2_barplot_kon.png")

# ============================================================================
# VG: UTvecklad klass med flera analyser
# ============================================================================
print("\n" + "=" * 80)
print("VG: UTvecklad klass med flera analyser")
print("=" * 80)

class AdvancedHealthAnalyzer(HealthAnalyzer):
    """
    En utökad version av HealthAnalyzer som inkluderar avancerade analyser:
    - Konfidensintervall (normalapproximation och bootstrap)
    - Hypotesprövning (t-test och permutationstest)
    - Simuleringar
    - Linjär regression
    - PCA
    """
    
    def __init__(self, df):
        """Initierar AdvancedHealthAnalyzer."""
        super().__init__(df)
    
    def confidence_interval_normal(self, column, confidence_level=0.95):
        """
        Beräknar konfidensintervall med normalapproximation.
        
        Args:
            column (str): Kolumnnamn
            confidence_level (float): Konfidensnivå (0-1)
            
        Returns:
            tuple: (lower, upper, mean) - Nedre, övre gräns och medelvärde
        """
        data = self.df[column]
        mean = data.mean()
        std = data.std()
        n = len(data)
        z_score = stats.norm.ppf(1 - (1 - confidence_level) / 2)
        margin = z_score * (std / np.sqrt(n))
        return mean - margin, mean + margin, mean
    
    def confidence_interval_bootstrap(self, column, n_bootstrap=10000, confidence_level=0.95):
        """
        Beräknar konfidensintervall med bootstrap-metoden.
        
        Args:
            column (str): Kolumnnamn
            n_bootstrap (int): Antal bootstrap-iterationer
            confidence_level (float): Konfidensnivå (0-1)
            
        Returns:
            tuple: (lower, upper, mean) - Nedre, övre gräns och medelvärde
        """
        data = self.df[column]
        n = len(data)
        bootstrap_means = []
        
        for _ in range(n_bootstrap):
            sample = np.random.choice(data, size=n, replace=True)
            bootstrap_means.append(sample.mean())
        
        bootstrap_means = np.array(bootstrap_means)
        lower = np.percentile(bootstrap_means, 100 * (1 - confidence_level) / 2)
        upper = np.percentile(bootstrap_means, 100 * (1 + confidence_level) / 2)
        return lower, upper, bootstrap_means.mean()
    
    def hypothesis_test_t(self, group_col, value_col, group1, group2, alternative='two-sided'):
        """
        Utför t-test mellan två grupper.
        
        Args:
            group_col (str): Kolumn för gruppindelning
            value_col (str): Kolumn med värden att jämföra
            group1: Värde för grupp 1
            group2: Värde för grupp 2
            alternative (str): 'two-sided', 'greater', 'less'
            
        Returns:
            tuple: (t_stat, p_value) - T-statistik och p-värde
        """
        data1 = self.df[self.df[group_col] == group1][value_col]
        data2 = self.df[self.df[group_col] == group2][value_col]
        t_stat, p_val = stats.ttest_ind(data1, data2, equal_var=True, alternative=alternative)
        return t_stat, p_val
    
    def simulate_disease(self, n_simulations):
        """
        Simulerar sjukdomsförekomst baserat på observerad andel.
        
        Args:
            n_simulations (int): Antal simuleringar
            
        Returns:
            float: Medel andel med sjukdom i simuleringen
        """
        disease_proportion = self.df['disease'].mean()
        simulated = np.random.binomial(n=1, p=disease_proportion, size=n_simulations)
        return simulated.mean()
    
    def linear_regression(self, X_col, y_col):
        """
        Utför enkel linjär regression.
        
        Args:
            X_col (str): Förklarande variabel
            y_col (str): Responsvariabel
            
        Returns:
            tuple: (slope, intercept, r2, mse) - Lutning, intercept, R², MSE
        """
        X = self.df[[X_col]].values
        y = self.df[y_col].values
        model = LinearRegression().fit(X, y)
        y_pred = model.predict(X)
        r2 = r2_score(y, y_pred)
        mse = mean_squared_error(y, y_pred)
        return model.coef_[0], model.intercept_, r2, mse
    
    def pca_analysis(self, columns, n_components=2):
        """
        Utför PCA-analys på utvalda kolumner.
        
        Args:
            columns (list): Lista av kolumnnamn att inkludera
            n_components (int): Antal huvudkomponenter
            
        Returns:
            tuple: (pca, explained_variance_ratio_, components_) - PCA-objekt, förklarad varians, komponenter
        """
        data = self.df[columns]
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(data)
        pca = PCA(n_components=n_components)
        pca.fit(scaled_data)
        return pca, pca.explained_variance_ratio_, pca.components_

# Skapa en instans av AdvancedHealthAnalyzer
print("\nTestar AdvancedHealthAnalyzer-klass:")
adv_analyzer = AdvancedHealthAnalyzer(df)

# Test: Konfidensintervall
print("\nKonfidensintervall för systolic_bp:")
ci_lower, ci_upper, ci_mean = adv_analyzer.confidence_interval_normal('systolic_bp')
print(f"Normalapproximation: [{ci_lower:.2f}, {ci_upper:.2f}], medel: {ci_mean:.2f}")

ci_lower_boot, ci_upper_boot, ci_mean_boot = adv_analyzer.confidence_interval_bootstrap('systolic_bp', n_bootstrap=1000)
print(f"Bootstrap: [{ci_lower_boot:.2f}, {ci_upper_boot:.2f}], medel: {ci_mean_boot:.2f}")

# Test: Hypotesprövning
print("\nHypotesprövning: Rökare vs Icke-rökare (blodtryck)")
t_stat, p_val = adv_analyzer.hypothesis_test_t('smoker', 'systolic_bp', 'Yes', 'No', alternative='greater')
print(f"T-statistik: {t_stat:.4f}")
print(f"p-värde: {p_val:.4f}")

# Test: Simulering
print("\nSimulering sjukdomsförekomst (1000 personer):")
sim_proportion = adv_analyzer.simulate_disease(1000)
actual_proportion = df['disease'].mean()
print(f"Simulerad andel: {sim_proportion:.4f}")
print(f"Verklig andel: {actual_proportion:.4f}")

# ============================================================================
# 2. LINJÄR ALGEBRA I PRAKTIKEN (G)
# ============================================================================
print("\n" + "=" * 80)
print("2. LINJÄR ALGEBRA I PRAKTIKEN (G)")
print("=" * 80)

# Enkel linjär regression för att förutsäga blodtryck från ålder
print("\n=== Enkel Linjär Regression ===")
print("Förutsäger systolic_bp från age")

slope, intercept, r2, mse = adv_analyzer.linear_regression('age', 'systolic_bp')
print(f"Lutning (slope): {slope:.4f} mmHg/år")
print(f"Intercept: {intercept:.2f} mmHg")
print(f"R²: {r2:.4f}")
print(f"MSE: {mse:.2f}")

# Visualisera regressionen
plt.figure(figsize=(10, 6))
X = df['age'].values
y = df['systolic_bp'].values

# Skapa regressionslinje
X_line = np.linspace(X.min(), X.max(), 100)
y_line = intercept + slope * X_line

# Plotta data och regressionslinje
plt.scatter(X, y, alpha=0.5, color='lightblue', label='Data')
plt.plot(X_line, y_line, color='red', linewidth=2, label=f'Regression: y = {slope:.2f}x + {intercept:.2f}')

plt.title('Enkel linjär regression: Blodtryck vs Ålder')
plt.xlabel('Ålder (år)')
plt.ylabel('Systoliskt blodtryck (mmHg)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('../output/del2_regression_age_bp.png')
plt.close()
print("Sparad som: ../output/del2_regression_age_bp.png")

# PCA-analys för att hitta mönster i datan
print("\n=== PCA Analys ===")

# Välj numeriska kolumner (exkludera id och disease för denna analys)
pca_columns = ['age', 'height', 'weight', 'systolic_bp', 'cholesterol']

pca, explained_variance, components = adv_analyzer.pca_analysis(pca_columns, n_components=2)

print(f"Förklarad varians per komponent: {explained_variance}")
print(f"Total förklarad varians: {sum(explained_variance):.4f}")
print(f"\nKomponenter (eigenvectors):\n{components}")

# Visualisera PCA-resultatet
data = df[pca_columns]
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)
pca_result = pca.transform(scaled_data)

plt.figure(figsize=(12, 8))
scatter = plt.scatter(pca_result[:, 0], pca_result[:, 1], c=df['systolic_bp'], cmap='viridis', alpha=0.6)
plt.colorbar(scatter, label='Systoliskt blodtryck (mmHg)')
plt.title('PCA: Huvudkomponenter färgade efter blodtryck')
plt.xlabel(f'PC1 ({explained_variance[0]*100:.1f}% förklarad varians)')
plt.ylabel(f'PC2 ({explained_variance[1]*100:.1f}% förklarad varians)')
plt.grid(True, alpha=0.3)
plt.savefig('../output/del2_pca.png')
plt.close()
print("Sparad som: ../output/del2_pca.png")

# ============================================================================
# VG: Multipel regression
# ============================================================================
print("\n" + "=" * 80)
print("VG: MULTIPLE REGRESSION")
print("=" * 80)

# Multipel linjär regression för att förutsäga blodtryck
print("\n=== Multipel Linjär Regression ===")
print("Förutsäger systolic_bp från age, weight, och cholesterol")

# Förbered data
X = df[['age', 'weight', 'cholesterol']].values
y = df['systolic_bp'].values

# Dela upp i tränings- och testdata
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Skapa och träna modellen
model = LinearRegression()
model.fit(X_train, y_train)

# Förutsägelser
y_pred = model.predict(X_test)

# Utvärdering
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print(f"Koefficienter: {model.coef_}")
print(f"Intercept: {model.intercept_:.2f}")
print(f"R² (test): {r2:.4f}")
print(f"MSE (test): {mse:.2f}")

# Förklara koefficienter
feature_names = ['age', 'weight', 'cholesterol']
feature_units = ['år', 'kg', 'mmol/L']
print("\nTolkning av koefficienter (övriga variabler hålls konstanta):")
for name, unit, coef in zip(feature_names, feature_units, model.coef_):
    print(f"  {name}: {coef:+.4f} mmHg per {unit}")

# ============================================================================
# 3. UTÖKAD ANALYS OCH VISUALISERING (G)
# ============================================================================
print("\n" + "=" * 80)
print("3. UTÖKAD ANALYS OCH VISUALISERING (G)")
print("=" * 80)

# Relation mellan blodtryck och ålder per kön
print("\nSkapar: Blodtryck vs Ålder per Kön...")
plt.figure(figsize=(12, 6))
sns.regplot(x='age', y='systolic_bp', data=df[df['sex'] == 'M'], color='tab:blue', label='Män', seed=42, scatter_kws={'alpha':0.3}, line_kws={'linewidth':2})
sns.regplot(x='age', y='systolic_bp', data=df[df['sex'] == 'F'], color='tab:orange', label='Kvinnor', seed=42, scatter_kws={'alpha':0.3}, line_kws={'linewidth':2})
plt.title('Blodtryck vs Ålder per Kön')
plt.xlabel('Ålder (år)')
plt.ylabel('Systoliskt blodtryck (mmHg)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('../output/del2_blodtryck_alder_kon.png')
plt.close()
print("Sparad som: ../output/del2_blodtryck_alder_kon.png")

# Sjukdomsförekomst per kön och rökstatus
print("\nSkapar: Sjukdomsförekomst per Kön och Rökstatus...")
plt.figure(figsize=(12, 6))
sns.barplot(x='sex', y='disease', hue='smoker', data=df, errorbar=None, palette='Set2')
plt.title('Sjukdomsförekomst per Kön och Rökstatus')
plt.xlabel('Kön')
plt.ylabel('Andel med sjukdom')
plt.legend(title='Röker')
plt.grid(True, alpha=0.3, axis='y')
plt.savefig('../output/del2_sjukdom_kon_rok.png')
plt.close()
print("Sparad som: ../output/del2_sjukdom_kon_rok.png")

# Korrelationsmatris för numeriska variabler
print("\nSkapar: Korrelationsmatris...")
plt.figure(figsize=(10, 8))
corr_matrix = df[['age', 'height', 'weight', 'systolic_bp', 'cholesterol']].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, vmin=-1, vmax=1, fmt='.2f')
plt.title('Korrelationsmatris')
plt.savefig('../output/del2_korrelation.png')
plt.close()
print("Sparad som: ../output/del2_korrelation.png")

# 3D plot av ålder, vikt och blodtryck
print("\nSkapar: 3D Visualisering...")
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Färga punkter efter sjukdomsstatus
colors = ['tab:red' if d else 'tab:blue' for d in df['disease']]

scatter = ax.scatter(df['age'], df['weight'], df['systolic_bp'], c=colors, alpha=0.6, s=30)
ax.set_title('3D Visualisering: Ålder, Vikt och Blodtryck')
ax.set_xlabel('Ålder (år)')
ax.set_ylabel('Vikt (kg)')
ax.set_zlabel('Blodtryck (mmHg)')

# Lägg till färglegend
red_patch = mpatches.Patch(color='tab:red', label='Sjukdom')
green_patch = mpatches.Patch(color='tab:blue', label='Ingen sjukdom')
plt.legend(handles=[red_patch, green_patch])

plt.savefig('../output/del2_3d_visualisering.png')
plt.close()
print("Sparad som: ../output/del2_3d_visualisering.png")

# ============================================================================
# 4. LOGISTISK REGRESSION FÖR SJUKDOMSFÖRUTSÄGELSE (VG)
# ============================================================================
print("\n" + "=" * 80)
print("4. LOGISTISK REGRESSION FÖR SJUKDOMSFÖRUTSÄGELSE (VG)")
print("=" * 80)

# Logistisk regression för att förutsäga sjukdom
print("\n=== Logistisk Regression ===")
print("Förutsäger sjukdom från ålder, vikt, blodtryck, kolesterol och rökstatus")

# Förbered data (rökstatus kodas som 0/1)
log_features = ['age', 'weight', 'systolic_bp', 'cholesterol', 'smoker_yes']
X = df[['age', 'weight', 'systolic_bp', 'cholesterol']].assign(smoker_yes=(df['smoker'] == 'Yes').astype(int)).values
y = df['disease'].values
print(f"Andel med sjukdom: {y.mean():.3f} ({y.sum()} av {len(y)}) - obalanserade klasser")

# Dela upp i tränings- och testdata (stratifierat så att båda delarna får samma andel sjuka)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Skala data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Skapa och träna modellen
# class_weight='balanced' viktar upp den sällsynta klassen; annars förutsäger modellen "ingen sjukdom" för alla
log_model = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
log_model.fit(X_train_scaled, y_train)

# Förutsägelser
y_pred = log_model.predict(X_test_scaled)
y_pred_proba = log_model.predict_proba(X_test_scaled)[:, 1]

# Utvärdering
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_pred_proba)
baseline_accuracy = 1 - y_test.mean()

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")
print(f"ROC AUC: {roc_auc:.4f}")
print(f"Baslinje (gissa alltid 'ingen sjukdom'): accuracy {baseline_accuracy:.4f}")
print(f"\nKonfusionsmatris [[TN, FP], [FN, TP]]:\n{confusion_matrix(y_test, y_pred)}")

print("\nKoefficienter (standardiserade variabler):")
for name, coef in zip(log_features, log_model.coef_[0]):
    print(f"  {name}: {coef:.4f} (oddskvot per standardavvikelse: {np.exp(coef):.2f})")

# ROC-kurva
print("\nSkapar: ROC-kurva...")
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)

plt.figure(figsize=(10, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC-kurva (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Slumpmässig klassificering')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC-kurva för logistisk regression')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.savefig('../output/del2_roc_kurva.png')
plt.close()
print("Sparad som: ../output/del2_roc_kurva.png")

# ============================================================================
# METODVAL OCH MOTIVERING (VG)
# ============================================================================
print("\n" + "=" * 80)
print("VG: METODVAL OCH MOTIVERING")
print("=" * 80)

print("""
### Klassdesign

**HealthAnalyzer:**
- Syfte: Encapsulerar grundläggande analysfunktioner för återanvändbarhet och modularitet.
- Fördelar: Enkel att använda och utöka. Följer Single Responsibility Principle.
- Metoder: Beskrivande statistik, grundläggande visualiseringar.

**AdvancedHealthAnalyzer:**
- Syfte: Utökar HealthAnalyzer med avancerade statistiska metoder.
- Fördelar: Arv möjliggör kodåteranvändning. Centraliserar komplexa analyser.
- Metoder: Konfidensintervall (2 metoder), hypotesprövning (2 metoder), simulering, regression, PCA.
- Motivering: Genom att gruppera relaterade funktioner i klasser blir koden mer organiserad och lättare att underhålla.

### Linjär algebra tillämpningar

**Enkel linjär regression:**
- Matematisk grund: y = Xβ + ε, där β = (XᵀX)⁻¹Xᵀy
- Motivering: Ger en enkel modell för att förstå relationen mellan två variabler. R² visar hur mycket av variansen i y som förklaras av x.
- Källa: scikit-learn LinearRegression dokumentation

**Multipel linjär regression:**
- Matematisk grund: y = Xβ + ε, där X är en matris med flera förklarande variabler
- Motivering: Tillåter oss att kontrollera för fler variabler samtidigt, vilket ger en mer nyanserad förståelse av sambanden.
- Källa: scikit-learn LinearRegression dokumentation

**PCA:**
- Matematisk grund: Eigenvalue decomposition av covariansmatrisen XᵀX
- Motivering: Reducerar dimensionalitet och identifierar huvudsakliga variationskällor i datan.
- Källa: scikit-learn PCA dokumentation

**Logistisk regression:**
- Matematisk grund: log(odd) = Xβ, där odds = p/(1-p)
- Motivering: Lämplig för binär klassificering (sjukdom ja/nej). Ger både klassificering och sannolikhetsuppskattningar.
- Obalanserade klasser: Endast ca 6 % har sjukdom. Utan åtgärd förutsäger modellen "ingen sjukdom" för alla och får
  hög accuracy men recall 0. Därför används stratifierad uppdelning och class_weight='balanced', och modellen
  utvärderas med recall, precision, F1 och ROC AUC i stället för enbart accuracy.
- Källa: scikit-learn LogisticRegression dokumentation

### Visualiseringar

**3D-plot:**
- Motivering: tillåter oss att undersöka relationer mellan tre variabler samtidigt, vilket kan avslöja mönster som inte syns i 2D.
- Källa: matplotlib 3D plotting documentation

**Korrelationsmatris:**
- Motivering: Ger en snabb överblick över linear samband mellan alla par av variabler.
- Källa: seaborn heatmap documentation

### Utvärderingsmetoder

**R² (Coefficient of Determination):**
- Fördelar: Standardmått för hur väl modellen förklarar variansen i data.
- Nackdelar: Kan vara missvisande om modellen är överanpassad.

**MSE (Mean Squared Error):**
- Fördelar: Ger en skala i samma enheter som responsvariabeln.
- Nackdelar: Känsligt för outliers.

**ROC AUC:**
- Fördelar: Oberoende av vald tröskel och mindre påverkad av klassfördelningen än accuracy.
- Nackdelar: Med få positiva fall i testdata (ca 10 st) blir AUC osäker och kan variera mycket mellan uppdelningar.

### Sammanfattning
Valet av metoder grundas i statistisk teori och praktisk tillämpbarhet. För regression har vi använt både enkel och multipel regression för att förstå såväl enkla som komplexa samband. PCA används för att reducera dimensionalitet och identifiera huvudsakliga mönster. Logistisk regression är lämplig för vår binära klassificeringsuppgift. Alla metoder implementeras med scikit-learn som är standardbiblioteket för maskininlärning i Python.
""")

# ============================================================================
# RESULTAT OCH SLUTSATSER
# ============================================================================
print("=" * 80)
print("RESULTAT OCH SLUTSATSER")
print("=" * 80)
print(f"""
- Ålder är den starkaste förklaringen till blodtryck: +{slope:.2f} mmHg per år, R² = {adv_analyzer.linear_regression('age', 'systolic_bp')[2]:.2f}.
- Multipel regression (ålder, vikt, kolesterol) förklarar något mer av variansen: R² (test) = {r2:.2f}.
- PCA: två komponenter fångar {sum(explained_variance)*100:.0f} % av variansen i de fem numeriska variablerna.
- Sjukdom är ovanlig ({df['disease'].mean()*100:.1f} %). Logistisk regression når ROC AUC = {roc_auc:.2f}, dvs. ungefär
  som slumpen. Variablerna i datasetet räcker alltså inte för att förutsäga sjukdom på ett tillförlitligt sätt,
  och den höga accuracy som en naiv modell får ({baseline_accuracy*100:.0f} %) är missvisande.
""")

print("\n" + "=" * 80)
print("DEL 2 SLUTFÖR")
print("=" * 80)
