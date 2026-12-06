# 🎓 Student Outcomes Prediction: Early Warning for University Dropout, Tested on Two Datasets

> How early, and how accurately, can a university identify students at risk of dropping out? This project uses
> **real, openly published records of 4,424 university students** to build a reproducible early-warning system,
> measure how prediction improves through the first year, explain every prediction with SHAP and check that the
> model treats student groups fairly. The **same pipeline is then run unchanged on the Kaggle personalised learning
> dataset** (10,000 online learners) and the two sets of results are compared.

### 🔴 [Open the live interactive app](ADD-YOUR-STREAMLIT-LINK-HERE)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?style=flat)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-9B59B6?style=flat)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Data](https://img.shields.io/badge/Data-CC_BY_4.0-6C4BA6?style=flat)

---

## 🎯 Research Question

How early, and how accurately, can a university identify students at risk of dropping out, using information
available at enrolment and after each semester of the first year; which factors drive that risk; and does the
model perform fairly across student groups?

---

## 🔍 Key Findings

| | Finding |
|---|---|
| ⏱️ **Risk is visible from day one** | XGBoost reaches **ROC-AUC 0.83** using only information available at enrolment |
| 📈 **One semester makes a big difference** | AUC rises to **0.91 after semester 1** and **0.92 after semester 2**; after semester 1 the model catches **78%** of future dropouts (F1 0.77) |
| 📚 **First-semester results are the strongest signal** | The number of units passed in semester 1 is by far the most important feature (SHAP), followed by degree course, tuition fees, age at enrolment and semester grade |
| 💷 **Money matters** | Students with tuition fees in arrears dropped out at **87%**, compared with **25%** for those up to date |
| ⚖️ **Simple models are nearly as good** | Logistic Regression is within **0.01 AUC** of XGBoost at every stage, so a transparent model is a realistic choice for a university |
| 🎓 **"Still enrolled" is the hardest outcome** | In the three-outcome model, F1 is 0.82 for dropout and 0.87 for graduate but only 0.51 for students still enrolled |
| 🔁 **Trustworthy results** | Every number is reproduced by `train.py` with a fixed seed; the same pipeline scores **AUC 0.50 on shuffled labels**, confirming there is no data leakage |

### Cross-validated ROC-AUC (5 folds)

| Stage | Logistic Regression | Random Forest | XGBoost |
|---|---|---|---|
| At enrolment | 0.820 | 0.820 | **0.826** |
| After semester 1 | 0.905 | 0.902 | **0.907** |
| After semester 2 | 0.922 | 0.920 | **0.924** |

---

## ⚖️ Same Pipeline, Two Datasets

The Kaggle *Personalized Learning and Adaptive Education* dataset, used in my
[personalised learning project](https://github.com/anujag14/Personalised_learning_analysis), was run through
exactly the same code: the same three models, class weights, stratified 5-fold cross-validation, seed 42 and
shuffled-label check.

| | Real university data | Kaggle learning data |
|---|---|---|
| Source | Peer-reviewed journal, CC BY 4.0 | Kaggle upload, collection method not stated |
| Students | 4,424 | 10,000 |
| Dropout rate | 32% | 20% |
| ROC-AUC, Logistic Regression | 0.905 (after semester 1) | 0.497 |
| ROC-AUC, Random Forest | 0.902 (after semester 1) | 0.500 |
| ROC-AUC, XGBoost | 0.907 (after semester 1) | 0.479 |
| AUC with shuffled labels | 0.500 | 0.477 |
| Strongest single link with dropout (abs. correlation) | 0.57 | 0.015 |
| Do related features agree? | Yes: semester 1 and 2 grades, r = 0.84 | No: quiz and final exam scores, r = 0.005 |

### Conclusions

1. **The data decides how useful the model is.** Identical code gives AUC 0.91 on real records and about 0.50
   (random guessing) on the Kaggle file. No algorithm can find a pattern that is not in the data.
2. **A shuffled-label test is a cheap and powerful check.** On real data, shuffling the labels destroys
   performance; on the Kaggle data it makes no difference, so there was nothing to learn.
3. **High headline scores need checking.** The 87% previously reported for the Kaggle data came from applying
   SMOTE before the train/test split. With a correct pipeline the score falls to chance.
4. **Explanations only mean something when the model has skill.** Real-data SHAP values highlight a few sensible
   drivers (units passed, course, tuition fees); Kaggle SHAP values are spread almost evenly because they describe
   noise.
5. **For real early-warning work, use real records and act early.** First-semester results, tuition fees and
   course explain most dropout risk, and a transparent Logistic Regression performs almost as well as XGBoost.

---

## 🖥️ Interactive App

Choose a dataset from the cards on the left (**Real university data**, **Kaggle learning data** or **Compare
both**), then a section from the timeline underneath.

**Real university data**

| Section | What you can do |
|---|---|
| 📌 **Overview** | Research question, key findings, how prediction improves through the first year |
| 🔎 **Explore** | Outcomes by degree course, dropout rates by fees, scholarship, age, gender and more |
| ⏱️ **Early warning** | Cross-validated metrics, ROC curves, an alert-threshold slider, calibration |
| 🔍 **Explainability** | SHAP feature importance and summary plot at each stage |
| 🎯 **Risk estimator** | Enter a student profile and get a risk score with the reasons behind it |
| ⚖️ **Fairness** | Recall, precision and AUC by gender, age group, scholarship, nationality and attendance |
| 🎓 **Three outcomes** | Dropout, still enrolled or graduate, with a confusion matrix |
| 🔁 **Reproduce** | Commands, fixed settings, library versions, data source and licence |

**Kaggle learning data**

| Section | What you can do |
|---|---|
| 📌 **Overview** | Cross-validated AUC for each model next to the random-guessing line |
| 🔎 **Explore and realism** | Dropout rates by group with chi-square tests, feature distributions, a correlation heatmap |
| ⏱️ **Models** | Metrics table, ROC curves and the predicted-risk overlap |
| 🔍 **Explainability** | SHAP importance, and why it should not be read as a cause |

**Compare both:** model skill side by side, feature signal strength, risk separation, a summary table and
conclusions.

---

## ⚙️ Methodology

```
Real student records (4,424 students, 34 features, 3 outcomes)
        ↓
Three prediction stages
   • At enrolment: demographics, socio-economic, application and macro-economic data
   • After semester 1: + first-semester results
   • After semester 2: + second-semester results
        ↓
Models: Logistic Regression · Random Forest · XGBoost (class weights, no synthetic data)
        ↓
Evaluation: stratified 5-fold cross-validation (seed 42) + 20% hold-out set for charts
        ↓
Checks: majority-class baseline · shuffled-label test · calibration · fairness by group
        ↓
Explainability: SHAP (TreeExplainer)
        ↓
Comparison: the same models and settings on the Kaggle personalised learning dataset
```

---

## 🔁 Reproduce Every Number

```bash
git clone https://github.com/anujag14/student_outcomes_prediction.git
cd student_outcomes_prediction
pip install -r requirements.txt
python train.py        # about 1 minute: writes results/ for both datasets, including the
                       # hold-out predictions and SHAP values the app loads, so it opens quickly
streamlit run app.py
```

---

## 🗂️ Repository Structure

```
student_outcomes_prediction/
├── app.py                                    # Streamlit app
├── so_core.py                                # shared data loading, feature stages and model definitions
├── train.py                                  # reproduces all cross-validated results
├── requirements.txt
├── .streamlit/config.toml                    # app theme
├── data/
│   ├── student_dropout_academic_success.csv  # 4,424 students (CC BY 4.0)
│   └── personalized_learning_dataset.csv     # 10,000 learners (Kaggle), for comparison
├── results/                                  # outputs of train.py
│   ├── cv_metrics.csv · cv_multiclass.csv
│   ├── sanity_checks.json · versions.json
│   ├── kaggle_cv_metrics.csv · kaggle_sanity_checks.json
│   └── holdout_*.csv · shap_real.npz · shap_kaggle.csv   # saved predictions the app loads
└── README.md
```

---

## 📊 Data Source and Licence

- **Dataset:** *Predicting Student Dropout and Academic Success*, Polytechnic Institute of Portalegre, Portugal.
  4,424 undergraduate students enrolled between 2008/09 and 2018/19 across 17 degree courses.
- **Citation:** Realinho, V., Machado, J., Baptista, L. & Martins, M. V. (2022). Predicting Student Dropout and
  Academic Success. *Data*, 7(11), 146. https://doi.org/10.3390/data7110146
- **Data DOI:** https://doi.org/10.5281/zenodo.5777339 · **Licence:** CC BY 4.0
- Also listed in the UCI Machine Learning Repository (dataset 697), where a later release adds the previous
  qualification grade and the admission grade.
- **Comparison dataset:** *Personalized Learning and Adaptive Education* dataset, Kaggle (10,000 online learners).
  Used for comparison only; its collection method is not documented.

---

## ⚠️ Limitations

- The data comes from one Portuguese institution, so results may not transfer directly to other universities.
- *Tuition fees up to date* and *debtor* are recorded as current status, so at the enrolment stage they may carry
  information from later in the year; a production system should use values as of the prediction date.
- Predicted risk scores are best used to rank students for support, not as exact probabilities.
- An early-warning system should lead to support, never to penalties, and should be reviewed with students and
  staff.

---

## 👩‍💻 Author

**Anuja Gaikwad**, MSc Data Science (Distinction), Coventry University
📧 anujag1430@gmail.com &nbsp;|&nbsp; 🔗 [LinkedIn](https://www.linkedin.com/in/anujagaikwad) &nbsp;|&nbsp; 🐙 [GitHub](https://github.com/anujag14)

## 📄 License

Code: MIT License. Real data: CC BY 4.0 (Realinho et al., 2022). Comparison data: see its Kaggle page.


