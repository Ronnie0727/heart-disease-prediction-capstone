# Reproducing and Extending: Heart Disease Prediction Using Machine Learning (`arXiv:2505.09969v1`)

**Author:** Advaith Sajith Nair (B.Tech AI & Data Science, Amrita Vishwa Vidyapeetham, Haridwar)  
**Dataset:** UCI Cleveland Heart Disease Dataset (`303` instances, `13` clinical features, binary target: `0 = Heart Disease`, `1 = Healthy`)

---

## 1. Repository Structure

```text
heart_disease_capstone/
├── heart.csv                                   # 303-row Cleveland Heart Disease dataset
├── heart_disease_capstone.ipynb                # Main Jupyter Notebook (Stage 1 Reproduction + Stage 2 Extensions)
├── requirements.txt                            # Python dependencies
├── README.md                                   # Documentation, run instructions, and experiment log
└── plots/
    ├── 01_correlation_heatmap.png              # Pearson correlation matrix across all 14 columns
    ├── 02_baseline_feature_importance.png      # Standardized Logistic Regression feature weights
    ├── 03_knn_k_curve.png                      # KNN train vs. test accuracy sweep (K = 1..20)
    ├── 04_extended_roc_curves.png              # Multi-model ROC-AUC curves (Class 0 = Heart Disease)
    └── 05_post_ohe_feature_importance.png      # Top 12 clinical features post One-Hot Encoding
    ```

---

## 2. How to Run the Code

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Ronnie0727/heart-disease-prediction-capstone.git
   cd heart-disease-prediction-capstone
   ```
2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Windows PowerShell: .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. **Run the Jupyter Notebook:**
   Open `heart_disease_capstone.ipynb` in VS Code or Jupyter Notebook and run all cells (`Cell 1` through `Cell 4`) sequentially. All high-resolution plots are automatically saved to `plots/`.

---

## 3. Experiment Log (Settings & Results)

*All experiments use a stratified 80/20 train-test split (`242` train / `61` test rows, `random_state=42`) and 5-fold cross-validation (`GridSearchCV`).*

| Exp ID | Stage | Model | Preprocessing & Key Hyperparameters | Test Accuracy | Disease Recall (Class 0) | Weighted F1 | ROC-AUC |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **EXP-01** | Paper Claim *(Ref)* | Random Forest *(Reported)* | Raw integers, `StandardScaler` *(paper text)* | `91.00%` *(claimed)* | `0.8800` *(claimed)* | `0.9100` | N/A |
| **EXP-02** | Stage 1 Baseline | Logistic Regression *(Default)* | Raw integers + `StandardScaler` (`C=1.0`) | `80.33%` | `0.7500` | `0.8012` | — |
| **EXP-03** | Stage 1 Baseline | KNN *(Default)* | Raw integers + `StandardScaler` (`n_neighbors=5`) | `80.33%` | `0.7857` | `0.8026` | — |
| **EXP-04** | Stage 1 Baseline | Random Forest *(Default)* | Raw integers + `StandardScaler` (`n_estimators=100`, `rs=42`) | `83.61%` | `0.7857` | `0.8348` | — |
| **EXP-05** | Stage 1 Tuned | LR / KNN / RF *(5-Fold CV)* | Raw integers + `StandardScaler` + `GridSearchCV` | `80.33%–83.61%` | `0.7500–0.7857` | `0.80–0.83` | — |
| **EXP-06** | Stage 2 Extension *(12-feat)* | Random Forest *(OHE)* | Leak-free `ColumnTransformer` (`OHE` + `StandardScaler`, `ca` omitted) | `75.41%` | `0.6429` | `0.7507` | `0.8647` |
| **EXP-07** | Stage 2 Extension *(12-feat)* | KNN / LR / Soft Voting *(OHE)* | Leak-free `ColumnTransformer` (`OHE` + `StandardScaler`, `ca` omitted) | `78.69%` | `0.7143–0.7500` | `0.7865` | `0.8323–0.8561` |
| **EXP-08** | Stage 2 Extension *(13-feat)* | **Logistic Regression *(Full OHE)*** | Leak-free `ColumnTransformer` (`cp, restecg, slope, thal, ca` OHE), cutoff `0.50` | **`86.89%`** | **`0.8214`** | **`0.8684`** | **`0.8994`** |
| **EXP-09** | Stage 2 Ensemble & Tuning | **Soft Voting Ensemble *(Full OHE)*** | Leak-free 13-feature `Pipeline` + **Clinical Cutoff $P(\text{Disease}) \ge 0.35$** (`0.50` Acc: `80.33%`) | **`81.97%`** | **`0.8571`** | **`0.8197`** | **`0.8961`** |

---

## 4. Key Findings & Audit Summary
1. **Paper Audit:** Reproducing `2505.09969v1` confirmed that Figure 4 reflects untuned baseline accuracies (~80–84%) rather than the 89–91% tuned figures cited on Page 7, and resolved swapped class descriptions (`0 = Heart Disease`, `1 = Healthy`), the `age` vs. `sex` feature commentary mix-up, and the `31 + 33 = 64` vs. `61` test support count error.
2. **Full 13-Feature OHE & Clinical Threshold Impact (`EXP-08` & `EXP-09`):** Properly encoding all five nominal categorical variables (`cp`, `restecg`, `slope`, `thal`, `ca`) inside a leak-free `ColumnTransformer` raises **Logistic Regression (Full OHE)** to **`86.89%` test accuracy and `0.8994` ROC-AUC**, while calibrating the **Soft Voting Ensemble** (`0.8961` ROC-AUC) to a clinical threshold of $P(\text{Disease}) \ge 0.35$ boosts **Heart Disease Recall (Class `0`) to `85.71%`** at **`81.97%` overall accuracy**.