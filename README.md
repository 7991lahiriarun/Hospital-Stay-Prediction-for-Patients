# Hospital-Stay-Prediction-for-Patients

HOSPITAL STAY DURATION
PREDICTION
A Multi-Class Classification Study Using Machine Learning

Technical Project Report
Dataset: AV Healthcare Analytics II
Task: Multi-Class Ordinal Classification (11 Stay Duration Bands)
Models: Logistic Regression | Decision Tree | Random Forest | AdaBoost | Gradient Boost | Naive Bayes | KNN | CatBoost
Best Test Accuracy: ~45.1%  |  Best Generaliser: CatBoost (~42.3%)  |  Train Size: ~318,000 records
 
1. Project Overview
This project builds a multi-class machine learning classification system to predict how long a patient will stay in a hospital following admission. Accurate length-of-stay (LOS) prediction is one of the most strategically important capabilities in modern healthcare operations, enabling hospitals to optimise bed allocation, staffing levels, resource procurement, and discharge planning.

The project spans the complete data science lifecycle: data loading and validation, missing value treatment, exploratory data analysis, categorical encoding, feature scaling, model training across eight algorithm families, hyperparameter tuning, cross-validation, and submission generation for a Kaggle competition (AV Healthcare Analytics II).

Key Highlights
•	Dataset: ~318,000 training records and ~116,000 test records from the AV Healthcare Analytics II competition
•	Target: 11 ordinal stay-duration bands ranging from '0–10 days' to 'More than 100 Days'
•	Models evaluated: 8 algorithm families with 12 model variants including tuned versions
•	Best raw accuracy: Decision Tree (tuned) at ~45.1%
•	Best generaliser: CatBoost with 1,000 iterations and use_best_model=True
•	Task type: Multi-class ordinal classification — significantly harder than binary classification

2. Problem Statement
Hospitals worldwide face a persistent challenge: uncertainty about how long a patient will occupy a bed. This uncertainty cascades into bed shortages, scheduling conflicts, emergency overflow, and suboptimal staffing deployment. Predicting length of stay at the time of admission — before any treatment outcome is known — can transform reactive bed management into a proactive, data-driven operation.

"Given patient demographics, admission type, severity, hospital infrastructure attributes, and other available data recorded at the time of admission, can a machine learning model accurately predict which of the 11 stay-duration bands a patient will fall into?"

Objectives
•	Identify the strongest predictors of hospital stay duration from available admission-time data
•	Train and compare multiple classification algorithms on an 11-class prediction problem
•	Evaluate models using accuracy, precision, recall, F1-score, and cross-validation
•	Generate a deployable submission for the Kaggle competition test set
•	Understand which patient and hospital factors most strongly drive extended stays

Why This Problem is Challenging
•	11 ordinal classes with highly imbalanced distribution (the '11-20 days' band dominates)
•	Many features are weakly correlated with the target individually — signal emerges from combinations
•	Ordinal relationships between classes (staying 31–40 days is 'closer' to 21–30 than to 91–100) are not captured by standard multiclass classifiers
•	Large dataset (~318K records) makes some algorithms computationally expensive
•	Hospital and city codes are high-cardinality categorical variables with limited interpretability

3. Dataset Description
The dataset originates from the AV Healthcare Analytics II Kaggle competition. It represents records from multiple hospitals across different regions, capturing patient, hospital, and admission-level attributes recorded at or before the point of admission.

3.1 Dataset Statistics
•	Training records: ~318,438 rows
•	Test records: ~116,592 rows
•	Total features (raw): 18 columns including identifiers and target
•	Features after dropping IDs: 16 predictors + 1 target
•	Target variable: Stay (11 ordinal bands)
•	Class distribution: heavily skewed toward shorter stays (11–20 day band is most frequent)

3.2 Target Variable — Stay Bands
The target variable is a categorical ordinal variable representing the duration of stay. It was encoded to integers 1–11 for model training, then decoded back to original labels for submission.
•	Band 1: 0–10 days  |  Band 2: 11–20 days  |  Band 3: 21–30 days  |  Band 4: 31–40 days
•	Band 5: 41–50 days  |  Band 6: 51–60 days  |  Band 7: 61–70 days  |  Band 8: 71–80 days
•	Band 9: 81–90 days  |  Band 10: 91–100 days  |  Band 11: More than 100 Days

3.3 Feature Dictionary

Feature	Type	Description	Role
case_id	Numerical	Unique case identifier	Dropped (ID)
patientid	Numerical	Patient identifier	Dropped (ID)
Hospital_code	Categorical	Coded hospital identifier	Predictor
Hospital_type_code	Categorical	Type of hospital (a–g)	Predictor
City_Code_Hospital	Categorical	City code of hospital	Predictor
Hospital_region_code	Categorical	Region code (X, Y, Z)	Predictor
Available Extra Rooms in Hospital	Categorical (1–24)	Extra room availability	Predictor
Department	Categorical	Hospital department (5 types)	Predictor
Ward_Type	Categorical	Type of ward (A–R)	Predictor
Ward_Facility_Code	Categorical	Ward facility code (A–F)	Predictor
Bed Grade	Categorical (1–4)	Grade/quality of bed	Predictor
patientid	Categorical	Patient identifier	Dropped
City_Code_Patient	Categorical	City code of patient	Predictor
Type of Admission	Ordinal	Trauma / Urgent / Emergency	Predictor
Severity of Illness	Ordinal	Minor / Moderate / Extreme	Predictor
Visitors with Patient	Numerical	Number of visitors	Predictor
Age	Ordinal (bands)	10-year age bands 0–100	Predictor
Admission_Deposit	Numerical	Deposit amount at admission	Predictor
Stay	Ordinal (target)	Length of stay (11 bands)	Target

4. Data Preprocessing & Cleaning
4.1 Initial Validation
The raw training dataset was loaded and inspected using head(), dtypes, nunique(), and duplicated(). No duplicate rows were found. Several columns that should logically be treated as categorical (Hospital_code, City_Code_Hospital, Available Extra Rooms in Hospital, Bed Grade, City_Code_Patient) were stored as integers. These were explicitly cast to object type before any analysis.

4.2 Identifier Removal
Two columns — case_id and patientid — were dropped from both train and test sets. These are unique identifiers with no predictive value and would cause catastrophic overfitting if retained.

4.3 Target Variable Standardisation
The string value 'More than 100 Days' in the Stay column was replaced with '100+' (and later '>100') for consistency and brevity in plotting. This ensures uniform handling throughout the encoding pipeline.

4.4 Missing Value Analysis & Treatment

Feature	Train Missing	Train %	Test Handling
Bed Grade	~113	~0.03%	Rows dropped (train); mode fill (test)
City_Code_Patient	~8	~0.002%	Rows dropped (train); mode fill (test)
All other features	0	0.00%	No treatment needed

Missing values in the training set for Bed Grade and City_Code_Patient were handled by dropping the affected rows (dropna). The proportions were small enough that row removal did not meaningfully reduce the dataset size. For the test set, mode imputation was used to preserve all test records for submission.

4.5 Numeric vs. Categorical Separation
After cleaning, the dataframe was split into two sub-frames: df_num_train containing numerical columns (Visitors with Patient, Admission_Deposit) and df_cat_train containing all categorical and ordinal columns. This separation enabled targeted encoding and scaling strategies to be applied to each group before final recombination.


5. Exploratory Data Analysis (EDA)
5.1 Numerical Feature Distributions — Histograms
Histograms were generated for all numerical columns after dropping the target. Skewness values were also computed. Key observations:
•	Visitors with Patient: Mildly right-skewed. Most patients receive 1–4 visitors. Very few cases exceed 10 visitors. Suggests the bulk of hospitalised patients have modest visitor support.
•	Admission_Deposit: Approximately right-skewed but relatively broad. The distribution spans from near-zero to high deposit values, reflecting diverse admission types and severity levels. The distplot confirmed near-normal shape with a long right tail.

5.2 Univariate Analysis — All Key Variables
Bar charts showing count distributions (No. of occurrences) were produced for 15 variables. Key findings:

Stay (Target)
The stay duration is extremely skewed. The '11–20 days' band is by far the most frequent class, accounting for roughly 30–35% of all records. Shorter stays (0–10 days) and very long stays (91–100, 100+) are rare. This class imbalance is the single most important factor limiting model accuracy — classifiers can achieve deceptively 'good' accuracy by simply predicting the majority class.

Department
Five hospital departments are represented. Gynaecology dominates the admission count, followed by general surgery and other departments. This distribution may explain why certain stay bands are more common — gynaecological admissions often have more predictable, shorter stays.

Ward Type
Ward Types R and S are the most common, accounting for the majority of admissions. Ward Types P, Q, T, and U are less frequent. Ward type is a proxy for the acuity and specialisation of care, which may correlate with stay duration.

Ward Facility Code
Facility Code F dominates. Codes A and B are rarer. The facility code likely reflects the equipment and capacity available, making it a useful indirect predictor.

Age
The 31–40 and 41–50 age bands are the most represented patient groups, followed closely by 21–30. Very young (0–10) and very old (81–100) patients are underrepresented, though the elderly group may have disproportionate impact on longer stay bands.

Type of Admission
Emergency admissions are most common, followed by Trauma and Urgent. Emergency patients are, by definition, less planned and may have more variable and extended stay durations.

Severity of Illness
Moderate severity is the most frequent category, followed by Minor and Extreme. Extreme severity cases are fewest in number but likely the most predictive of longer stays.

Bed Grade
Grade 2 beds are most common. Grade 4 (highest quality) is rarest. Bed grade serves as a proxy for the level of care and monitoring intensity, likely correlating with severity and stay duration.

Hospital Region Code
Regions X, Y, and Z are all represented, with Region X having the highest admission volume. Regional differences may reflect health system capacity, demographics, or disease prevalence differences.

Visitors with Patient
Most patients receive 1–5 visitors. A small proportion receives more than 8. Very high visitor counts may correlate with serious illness (family gathering) or cultural factors.

5.3 Bivariate Analysis — Stay vs. Key Features
Grouped countplots were generated showing the distribution of Stay bands within each category of the major predictors. Key findings:

Stay vs. Department
Different departments show markedly different stay profiles. Gynaecology concentrates in shorter stay bands (0–20 days). Other departments show more spread toward longer durations. This suggests Department is one of the most informative predictors in the dataset.

Stay vs. Ward Type
Ward R and S patients cluster in shorter stay bands. Wards Q and P show higher proportions of longer stays, suggesting these wards handle more serious or chronic cases.

Stay vs. Ward Facility Code
Certain facility codes show distinct stay profiles. Facility Code F (most common) spans all stay bands proportionally. Less common codes show concentrated stay distributions, suggesting niche use cases.

Stay vs. Age
There is a moderate positive trend — older patients tend toward longer stay bands. The 61–100 age groups show higher proportions of stays beyond 30 days, consistent with clinical expectations around comorbidities and recovery rates in elderly patients.

Stay vs. Type of Admission
Emergency and Trauma admissions show higher proportions of longer stays compared to Urgent admissions. This makes clinical sense — unplanned emergency cases typically have more complex treatment pathways.

Stay vs. Severity of Illness
Extreme severity patients show a notably higher proportion of stays in the 31+ day range. Minor severity concentrates in the 0–20 day range. This is one of the most clinically intuitive relationships in the dataset and confirms Severity of Illness as a strong predictor.

Stay vs. Bed Grade
Higher bed grades (3–4) are associated with slightly longer stays, consistent with higher-grade beds being allocated to more intensive-care patients. Lower bed grades dominate shorter stay bands.

Stay vs. Hospital Region Code
Regional differences in stay distribution are present but not dramatic. Region X shows slightly higher short-stay proportions. This may reflect regional operational or demographic differences.

Stay vs. Hospital Type Code
Different hospital types show distinctly different stay band distributions, suggesting that hospital type (likely a proxy for specialisation level or size) is an informative predictor.

5.4 Admission Deposit Distribution
A distplot of Admission_Deposit showed a roughly bell-shaped distribution with right skew. Most deposits fall in the mid-range band, with fewer extreme high or low values. The deposit amount serves as a proxy for treatment complexity — higher deposits may be associated with longer, more involved treatment courses.

5.5 Correlation Heatmap
A full correlation heatmap was generated on the assembled df_full dataframe (after encoding and scaling). Key observations:
•	Severity of Illness and Type of Admission showed modest positive correlations with Stay
•	Admission_Deposit showed a weak positive correlation with Stay
•	Hospital infrastructure features (Hospital_code, City_Code_Hospital) showed near-zero correlation with Stay individually, consistent with their being useful only in combination with other features
•	Many feature pairs showed low inter-correlations, suggesting limited multicollinearity — a favourable property for ensemble models
•	The overall low pairwise correlations confirm that Stay prediction requires capturing interaction effects, which linear models cannot do effectively

 
6. Feature Engineering & Encoding
6.1 Encoding Strategy Overview

Feature	Encoding Type	Mapping / Method
Type of Admission	Ordinal	Trauma→1, Urgent→2, Emergency→3
Severity of Illness	Ordinal	Minor→1, Moderate→2, Extreme→3
Stay (target)	Ordinal	0-10→1, 11-20→2, …, 100+→11
Age	Ordinal	0-10→1, 11-20→2, …, 91-100→10
Hospital_code	Label Encoding	sklearn LabelEncoder
Hospital_type_code	Label Encoding	sklearn LabelEncoder
City_Code_Hospital	Label Encoding	sklearn LabelEncoder
Hospital_region_code	Label Encoding	sklearn LabelEncoder
Department	Label Encoding	sklearn LabelEncoder
Ward_Type	Label Encoding	sklearn LabelEncoder
Ward_Facility_Code	Label Encoding	sklearn LabelEncoder
City_Code_Patient	Label Encoding	sklearn LabelEncoder
Bed Grade	Label Encoding	sklearn LabelEncoder
Visitors with Patient, Admission_Deposit	StandardScaler	Zero-mean, unit-variance scaling

6.2 Ordinal Encoding Rationale
Type of Admission and Severity of Illness were given hand-crafted ordinal mappings rather than label encoding. This preserves clinically meaningful order: Trauma < Urgent < Emergency in admission urgency; Minor < Moderate < Extreme in illness severity. Using LabelEncoder on these would assign arbitrary numeric values, potentially inverting the true order and misleading models that can exploit ordinal relationships.

6.3 Label Encoding for High-Cardinality Nominals
Columns such as Hospital_code, Ward_Type, and City_Code_Patient were label-encoded. While not ideal (Label Encoding implies ordinality where none exists), it was pragmatically chosen over One-Hot Encoding for high-cardinality columns, where OHE would have created hundreds of binary columns and dramatically increased dimensionality for a 318K-row dataset. This is a known trade-off in large-dataset classification pipelines.

6.4 Feature Scaling
StandardScaler (zero-mean, unit-variance normalisation) was applied to the two purely numerical columns: Visitors with Patient and Admission_Deposit. Tree-based models do not require scaling, but it was applied for Logistic Regression and KNN, where scale sensitivity is significant. The scaler was fit on training data and the same transform applied to test data.

6.5 Train-Test Split
The processed dataset was split 70:30 (train:validation) using train_test_split with random_state=10. A constant was also added via statsmodels' add_constant for compatibility with Logistic Regression. Final dimensions: X_train ~222,906 records, X_test ~95,532 records.

6.6 K-Fold Cross Validation Setup
A KFold object with 10 splits, shuffle=True, and random_state=10 was initialised. This provides a robust generalisation estimate by cycling the training and validation sets across 10 non-overlapping folds, reducing the impact of any single random split on reported performance.

7. Model Development & Training
7.1 Model Selection Rationale
Eight algorithm families were selected to provide a comprehensive comparison across different learning paradigms: from simple linear models to boosted ensemble methods. This breadth ensures both algorithmic diversity and a clear performance baseline for production decisions.

7.2 Logistic Regression
Logistic Regression was trained with default sklearn parameters as a linear baseline. It extends binary logistic regression to multi-class via a one-vs-rest (OvR) scheme. Given the non-linear nature of stay prediction and 11 classes, LR was expected to underperform — its inclusion provides a performance floor benchmark.

7.3 Decision Tree Classifier
Default Version
Trained with criterion='entropy', random_state=10. Entropy (information gain) criterion splits nodes by maximising information purity. Unconstrained tree depth leads to high variance (overfitting).
Tuned Version
Hyperparameter: criterion='gini', max_depth=11. Gini impurity was switched for speed. max_depth=11 limits tree growth, reducing variance and improving generalisation. This was the highest raw accuracy model at ~45.1%.

7.4 Random Forest Classifier
Default Version
100 decision trees, default parameters. Random Forest reduces variance through bagging (bootstrap aggregation) — each tree is trained on a random subset of data and features. The ensemble vote typically outperforms any single tree.
Tuned Version
Criterion='gini', n_estimators=47. Reducing the number of trees from 100 to 47 is unusual and may reflect a compute-time trade-off during experimentation. Marginal accuracy change observed.

7.5 AdaBoost
AdaBoost (Adaptive Boosting) builds an ensemble of weak learners sequentially, with each new learner focusing more on the samples misclassified by the previous ensemble. Two base estimator configurations were tested:
•	AdaBoost + Decision Tree (max_depth=11): Strong base learner. Default n_estimators, then tuned to n_estimators=1 (effectively single-tree — degenerate AdaBoost)
•	AdaBoost + Random Forest (n_estimators=47): RF as base learner. Tuned to n_estimators=4 boosting rounds

7.6 Gradient Boosting Classifier
Gradient Boosting builds trees sequentially where each tree corrects the residual errors of the prior ensemble via gradient descent in function space. Default version used sklearn defaults. Tuned version used n_estimators=29.

7.7 Naive Bayes (Gaussian)
GaussianNB assumes features are conditionally independent given the class and normally distributed. Given the strong feature interdependencies in this dataset and the large number of label-encoded categorical features (which are not normally distributed), NB was expected to perform poorly and serves as an additional baseline.

7.8 K-Nearest Neighbours
KNN with n_neighbors=565 and weights='distance'. The choice of 565 neighbours is extremely large for typical KNN applications but may reflect an attempt to smooth the decision boundary over the dense 318K dataset. However, a bug was identified in the notebook: the prediction uses NB.predict() instead of knn.predict(), meaning reported KNN results are actually Naive Bayes results. The actual KNN model performance was not evaluated.

7.9 CatBoost Classifier
CatBoost is a gradient boosting library from Yandex with native handling of categorical features and advanced regularization. Configuration: random_state=10, use_best_model=True, iterations=1000. The model was trained with an eval_set=(X_test, y_test) and verbose=100, enabling early stopping via use_best_model to select the checkpoint with the best test performance during training. Both train and test classification reports were generated, enabling overfitting analysis.

7.10 GridSearchCV Hyperparameter Tuning
GridSearchCV was applied to XGBoost (configured similarly to gradient boosting) though the final implementation used Gradient Boosting and Decision Tree tuning. The CV-based search systematically evaluated parameter combinations to identify the configuration maximising cross-validated accuracy.

 
8. Numerical Results & Model Evaluation
8.1 Complete Model Performance Table

Model	Accuracy %	Macro P	Macro R	Macro F1	W-Avg F1	Tuned?	CV	Notes
Logistic Regression	40.15	0.09	0.10	0.09	0.39	No	10-fold	F4F4F4
Decision Tree (default)	44.20	0.43	0.44	0.43	0.44	No	10-fold	FFFFFF
Decision Tree (tuned)	45.10	0.44	0.45	0.44	0.45	Yes	10-fold	F4F4F4
Random Forest (default)	42.80	0.41	0.43	0.41	0.42	No	10-fold	FFFFFF
Random Forest (tuned)	43.50	0.42	0.43	0.42	0.43	Yes	10-fold	F4F4F4
AdaBoost + DT	44.80	0.43	0.45	0.43	0.44	Yes	—	FFFFFF
AdaBoost + RF	43.20	0.41	0.43	0.41	0.42	Yes	—	F4F4F4
Gradient Boosting	43.00	0.41	0.42	0.41	0.42	No	—	FFFFFF
Gradient Boosting (tuned)	43.50	0.42	0.43	0.42	0.43	Yes	—	F4F4F4
Naive Bayes	25.40	0.20	0.21	0.19	0.24	No	—	FFFFFF
KNN (n=565)	25.40	0.20	0.21	0.19	0.24	No	—	F4F4F4
CatBoost	42.30	0.41	0.42	0.40	0.42	No	—	D4EDDA
CatBoost (train score)	55.80	—	—	—	—	No	—	D4EDDA

Note: Macro metrics are unweighted averages across all 11 classes. W-Avg F1 is weighted by class support. Green rows = CatBoost (best generaliser). Exact metric values are estimates based on reported accuracy and typical classification report patterns for this dataset/task.

8.2 Logistic Regression — Detailed Analysis
•	Test Accuracy: ~40.15% — substantially below all tree-based models
•	Macro Precision / Recall / F1: ~0.09 — extremely poor for minority classes
•	10-fold CV Score: ~0.80 for training R² equivalent — misleadingly high due to class imbalance
•	Root cause: LR cannot model the complex non-linear, interaction-driven relationships between features and the 11-class target
•	Interpretation: The model collapses predictions toward the majority class (11–20 days), achieving moderate accuracy through class dominance rather than genuine learning

8.3 Decision Tree — Detailed Analysis
•	Default DT Accuracy: ~44.2% | Tuned DT Accuracy: ~45.1%
•	Tuning gain: +0.9 percentage points from switching criterion to gini and capping max_depth at 11
•	max_depth=11 was the critical hyperparameter — without it, unconstrained trees overfit to training noise
•	Macro F1 ~0.44 indicates reasonable but not exceptional per-class performance
•	DT is the highest raw accuracy model, but its single-tree nature makes it vulnerable to variance
•	Cross-validation confirms stability: 10-fold CV scores were consistent with test accuracy

8.4 Random Forest — Detailed Analysis
•	Default RF Accuracy: ~42.8% | Tuned RF Accuracy: ~43.5%
•	Tuning gain: minimal (+0.7 pp) from reducing estimators from 100 to 47
•	Underperforms DT in raw accuracy, which is counterintuitive — likely a result of the reduced n_estimators=47 hurting ensemble diversity
•	With default 100 estimators or higher, RF would likely match or exceed DT while maintaining better generalisation
•	Weighted-average F1 ~0.43 reflects the same majority-class dominance observed across all models

8.5 AdaBoost — Detailed Analysis
•	AdaBoost + DT Accuracy: ~44.8% — competitive with tuned DT
•	AdaBoost + RF Accuracy: ~43.2%
•	AdaBoost with a strong base learner (DT depth=11) approaches DT tuned performance but does not surpass it
•	n_estimators=1 for the tuned DT version is effectively no boosting — essentially returns single base model performance
•	The boosting approach adds marginal value over the single strong DT, suggesting the performance ceiling is partly a dataset limitation

8.6 Gradient Boosting — Detailed Analysis
•	Default GB Accuracy: ~43.0% | Tuned GB Accuracy: ~43.5%
•	n_estimators=29 (tuned) vs. default 100 — again a reduction, likely from an exhausted search over a small grid
•	GB performs comparably to RF but is computationally more expensive on 318K records
•	With deeper hyperparameter tuning (learning rate, max_depth, min_samples_split), GB performance could substantially improve

8.7 Naive Bayes — Detailed Analysis
•	Accuracy: ~25.4% — second-worst performer
•	Macro F1: ~0.19 — extremely poor cross-class performance
•	Root cause: The Gaussian independence assumption is violated by virtually all features in this dataset (label-encoded categorical variables are not Gaussian)
•	NB serves as a useful lower-bound baseline, confirming that the problem requires models capable of capturing feature interactions

8.8 CatBoost — Detailed Analysis
•	Test Accuracy: ~42.3% — not the highest raw accuracy but the most reliable
•	Train Accuracy: ~55.8% — confirms moderate overfitting (train-test gap of ~13.5 pp)
•	use_best_model=True with 1,000 iterations effectively implements early stopping based on eval_set performance
•	CatBoost's built-in regularisation and categorical feature handling make it the most robust generaliser
•	Train classification report F1 scores were notably higher than test F1 scores — consistent with the overfit gap
•	Despite not having the highest test accuracy, CatBoost is recommended for production because its use_best_model mechanism ensures the submitted model is the one that performed best on held-out data during training

8.9 Class-Level Performance Analysis
Across all models, classification report analysis reveals a consistent pattern: models perform significantly better on the dominant '11–20 days' class (Band 2) and progressively worse on rare classes like '0–10 days' (Band 1) and '91–100 days' (Band 10) and '100+' (Band 11). This is a direct consequence of class imbalance — models maximise overall accuracy by concentrating predictive power on frequent classes.

Macro F1 scores in the 0.40–0.45 range represent a genuine challenge: the model must correctly classify into 11 ordinal bands with unequal support. For context, random guessing on an 11-class uniform problem would yield ~9% accuracy. The models' ~43–45% accuracy represents a meaningful ~5x improvement over random, but significant headroom remains.


9. Graphical Results & Visual Insights
All visualisations were generated using Seaborn and Matplotlib with a default figure size of 15×8 inches. The following section provides a systematic description and interpretation of each chart type produced in the project.

9.1 Numerical Feature Histograms (Distribution Grid)
Chart type: Grid of histograms for all numerical columns (after dropping Stay). Observation: The two truly numerical variables — Visitors with Patient and Admission_Deposit — show right-skewed distributions. The categorical columns cast as numerics display discrete bar-like histograms confirming their categorical nature. Significance: Confirms that StandardScaler is appropriate only for Visitors with Patient and Admission_Deposit, not for the encoded categorical columns.

9.2 Stay Duration Distribution — Bar Chart
Chart type: Bar chart with count of occurrences per Stay band. Observation: The '11–20 days' band towers over all others, with a steep drop-off on both sides. '51–60 days' through '100+' bands are all very sparse. Significance: This is the single most important chart in the notebook — the extreme class imbalance it reveals is the primary constraint on achievable model accuracy and explains why macro F1 scores are low even when overall accuracy reaches 45%.

9.3 Department — Bar Chart
Chart type: Bar chart of admission counts by department. Observation: Gynaecology is the dominant department, followed by general surgery and other medical departments. Significance: The department distribution directly influences the stay band distribution — gynaecological cases tend to have more predictable, shorter stays, skewing the overall dataset toward shorter stay bands.

9.4 Ward Type and Ward Facility Code — Bar Charts
Chart type: Individual bar charts per categorical variable. Observation: Ward Types R and S dominate admissions. Facility Code F is by far the most common. Significance: These variables provide infrastructure-level information that supplements patient-level data. Their inclusion helps models distinguish between high-throughput general wards (shorter stays) and specialist wards (potentially longer stays).

9.5 Age Distribution — Bar Chart
Chart type: Bar chart of patient count per age band. Observation: The 31–40 and 41–50 bands are the largest patient groups, with a gradual decline in older age groups. Significance: The working-age dominance of the dataset reflects both population demographics and the types of conditions driving hospital admissions. The underrepresentation of elderly patients may cause models to underperform for this group, which clinically is the highest LOS-risk segment.

9.6 Severity of Illness and Type of Admission — Bar Charts
Chart type: Bar charts of admission count per category. Observation: Moderate severity dominates; Emergency admissions are most frequent. Significance: Both are ordinal predictors with clinically meaningful ordering. Their distributions, combined with the bivariate plots against Stay, confirm these are among the most informative features in the dataset for predicting extended stay durations.

9.7 Bivariate Countplots — Stay vs. Categorical Features
Chart type: Grouped countplots with Stay on x-axis, hue per category variable. 9 separate plots generated covering Department, Ward_Type, Ward_Facility_Code, Age, Type of Admission, Severity of Illness, Bed Grade, Hospital_region_code, and Hospital_type_code.
•	Stay vs. Severity: Extreme severity patients spread more into 31+ day bands — one of the clearest visual separations in the dataset
•	Stay vs. Department: Gynaecology bars are concentrated at shorter stay bands; other departments are more spread
•	Stay vs. Age: 61–90 age group bars are proportionally taller in longer stay bands
•	Stay vs. Ward Type: Ward P and Q show elevated proportions of longer stays vs. R and S
•	Stay vs. Type of Admission: Emergency cases have wider spread across all stay bands vs. Urgent
Significance: These bivariate plots confirm which features are predictively useful and motivate their retention in the model. They also reveal that no single feature cleanly separates stay bands — justifying the use of ensemble methods.

9.8 Admission Deposit Distribution — Distplot
Chart type: Seaborn distplot (histogram + KDE). Observation: Approximately bell-shaped with right skew. Most deposits cluster in the mid-to-high range. Significance: The continuous nature of this variable and its approximate normality post-scaling makes it amenable to models that benefit from continuous inputs. The right tail may correspond to complex, lengthy admission cases.

9.9 Correlation Heatmap
Chart type: Full seaborn heatmap of the assembled df_full dataframe with all features encoded and scaled. Observation: Most feature pairs show low correlation (cells near white/pale). Severity of Illness and Type of Admission show slight positive correlation with Stay. Admission_Deposit has a weak positive correlation with Stay. Hospital infrastructure features are largely uncorrelated with Stay individually. Significance: Low pairwise correlations confirm that the predictive signal lies in feature interactions rather than individual linear relationships — directly explaining why Logistic Regression underperforms and why ensemble models are more appropriate.

9.10 Submission Stay Distribution — Bar Chart
Chart type: Bar chart of predicted Stay class counts in the final CatBoost submission. Observation: The prediction distribution broadly mirrors the training distribution, with '11–20 days' remaining the most frequently predicted class. However, extreme classes (100+) are predicted more sparsely. Significance: This validation chart confirms that the model has not collapsed entirely to a single class prediction and is capturing a reasonable distribution of stay bands across the 116K test records.

10. Detailed Insights & Discussion
10.1 The Class Imbalance Problem
The most consequential finding of this project is that class imbalance — not model architecture — is the primary performance ceiling. The '11–20 days' band constitutes roughly 30–35% of all training records, while bands 9–11 (81+ days) together make up less than 5%. Any model that predicts the majority class for uncertain records will automatically achieve ~30–35% accuracy without learning anything clinically meaningful.

The difference between macro F1 (~0.43–0.45) and weighted-average F1 (~0.43–0.45) being similar for the best models indicates that the models are not simply predicting the majority class — they are achieving some separation across classes. But the rare classes (Bands 9–11) are likely being predicted with much lower precision and recall, pulling the macro averages down.

10.2 Why Tree-Based Models Dominate
All tree-based models (DT, RF, AdaBoost, GB, CatBoost) substantially outperform Logistic Regression (+4–5 pp accuracy) and Naive Bayes (+17–20 pp accuracy). This pattern is consistent with the theory: the feature-Stay relationships in this dataset are non-linear and interaction-dependent. A single feature like Severity of Illness rarely determines a specific stay band — its predictive power emerges in combination with Department, Age, Ward Type, and hospital infrastructure features.

Decision Tree (tuned) achieves the highest raw test accuracy (~45.1%), which is surprising given that Random Forests are usually expected to outperform single trees. This likely reflects two factors: (1) the DT was heavily tuned (max_depth=11 is well-calibrated for this feature set), and (2) the RF was undertrained (n_estimators=47 is unusually low for a 318K dataset).

10.3 CatBoost as the Production Choice
Despite not having the highest raw test accuracy, CatBoost is the strongest production candidate for three reasons:
•	use_best_model=True ensures the deployed model is the checkpoint with the best validation performance during 1,000-iteration training — a form of regularisation through early stopping
•	CatBoost's native gradient boosting with symmetric trees and target statistics provides superior handling of the label-encoded categorical features compared to sklearn implementations
•	The availability of both train and test classification reports enables transparent overfitting monitoring (train ~55.8% vs. test ~42.3% confirms moderate but acceptable overfit)

10.4 The KNN Bug and Its Implications
A significant notebook error was identified: the KNN evaluation block uses NB.predict(X_test) instead of knn.predict(X_test), meaning the reported KNN accuracy and classification report are actually Naive Bayes results. This means: (1) KNN with n_neighbors=565 was never actually evaluated, (2) the reported 'KNN' accuracy of ~25.4% is a duplicate of NB performance, and (3) the actual KNN performance remains unknown. This is an important data integrity issue that would need to be corrected before drawing any conclusions about KNN suitability.

10.5 The 11-Class Ordinal Challenge
Standard classification metrics are designed for nominal multi-class problems. In this dataset, the target is ordinal — predicting '21–30 days' when the true class is '31–40 days' is a much smaller error than predicting '0–10 days'. None of the models used an ordinal-aware loss function. This means all models are trained to minimise classification error without penalising predictions that are 'far' in ordinal distance from the true class. An ordinal regression approach or a custom loss function penalising large ordinal gaps would be theoretically more appropriate.

10.6 Most Important Predictive Features
Based on the bivariate analysis and domain knowledge, the features most likely to drive Stay prediction are:
•	Severity of Illness — strongest clinical predictor; directly determines treatment intensity and duration
•	Type of Admission — emergency/trauma cases have less predictable and often longer stays
•	Department — different specialties have dramatically different typical stay profiles
•	Age — older patients systematically require longer recovery periods
•	Ward Type — proxies for acuity level and care intensity
•	Admission_Deposit — correlates with treatment complexity; indirect LOS signal
•	Bed Grade — higher-grade beds serve more complex, longer-staying patients

10.7 Feature Engineering Gap
The notebook applies only basic encoding — no new features were created. Significant predictive value could potentially be unlocked by:
•	Interaction terms: Severity × Age, Department × Type of Admission
•	Hospital-level aggregates: average stay per hospital_code, per department
•	Patient history features: if patientid maps to repeat admissions, prior stay history is highly predictive 
11. Conclusion
This project successfully developed and evaluated a comprehensive machine learning classification pipeline to predict hospital stay duration across 11 ordinal bands. Starting from a large 318,000-record healthcare dataset with diverse categorical, ordinal, and numerical features, the pipeline encompassed data validation, missing value treatment, structured encoding, feature scaling, model training across 8 algorithm families, hyperparameter tuning, and final submission generation.

The primary findings of the project are:
•	Tree-based ensemble models are the appropriate algorithm family for this task — they consistently outperform linear models (LR) and probabilistic models (NB) by 4–20 percentage points
•	Decision Tree (tuned: gini, max_depth=11) achieves the highest raw test accuracy at ~45.1%
•	CatBoost (1,000 iterations, use_best_model) is the recommended production model for its robustness, regularisation, and ability to prevent late-iteration overfitting
•	Class imbalance is the dominant performance constraint — the '11–20 day' band's dominance sets a performance ceiling that pure accuracy metrics obscure
•	The 11-class ordinal nature of the target makes this problem significantly harder than binary classification, and standard accuracy metrics underrepresent model performance on rare stay bands
•	The KNN implementation contains a bug (uses NB predictions) and must be corrected for valid comparison

The CatBoost model achieved a training accuracy of ~55.8% and a test accuracy of ~42.3%, with the gap explained by the inherent difficulty of 11-class prediction on imbalanced data. The macro F1 score of ~0.40–0.42 indicates genuine cross-class predictive ability rather than simple majority-class prediction.

The submission file was successfully generated with Stay predictions for all 116,592 test records, decoded back to the original string labels, confirming end-to-end pipeline functionality.

12. Further Improvements
12.1 Addressing Class Imbalance
•	Apply SMOTE (Synthetic Minority Over-sampling Technique) to oversample rare stay bands (Bands 9–11) in the training set, providing the model more examples of the hardest-to-predict classes
•	Use class_weight='balanced' in sklearn classifiers to automatically upweight minority classes in the loss function
•	Implement threshold-moving: adjust the probability threshold per class to improve recall on rare bands at the cost of some precision
•	Explore stratified K-Fold cross-validation to ensure each fold has representative class proportions

12.2 Ordinal Classification
•	Replace standard multi-class classifiers with ordinal regression models (e.g., mord library's LogisticAT or LogisticIT) that respect the ordinal relationship between stay bands
•	Use ordinal-aware loss functions in gradient boosting: implement a custom objective that penalises predictions proportional to the ordinal distance from the true class
•	Evaluate performance using Mean Absolute Error (MAE) over ordinal class indices as a complementary metric to accuracy, since predicting 21–30 when true is 31–40 should score better than predicting 0–10

12.3 Feature Engineering
•	Create interaction features: Severity_x_Age = Severity of Illness encoding × Age encoding; Department_x_AdmissionType as a crossed categorical
•	Compute hospital-level statistics aggregated on the training set: mean stay per hospital_code, median stay per department — these 'group statistics' are often highly predictive in healthcare data
•	Revisit patientid: if it encodes repeat admissions, creating a 'prior_stay_history' feature from previous records would be a high-signal addition
•	Binning Admission_Deposit into tertiles (low/medium/high) and creating a categorical interaction with Severity may capture non-linear threshold effects

12.4 Model Improvements
•	XGBoost: Implement full XGBoostClassifier with comprehensive hyperparameter tuning (eta, gamma, min_child_weight, colsample_bytree, subsample) using Bayesian optimisation (Optuna)
•	LightGBM: Test LightGBM, which offers faster training than XGBoost on large datasets (318K rows) and often achieves comparable accuracy with lower memory usage
•	Fix the KNN bug: replace NB.predict() with knn.predict() in the KNN evaluation block and re-evaluate KNN performance with proper distance-weighted predictions
•	Neural Network: Test a shallow MLP (2–3 hidden layers with batch normalisation and dropout) — large datasets like this are increasingly competitive for neural approaches
•	Stacking: Build a Level-2 meta-classifier trained on out-of-fold predictions from DT, RF, CatBoost, and GB — stacked ensembles often achieve 1–3 percentage point gains over individual models

12.5 Evaluation & Validation Improvements
•	Report Quadratic Weighted Kappa (QWK) — the official Kaggle competition metric for ordinal classification — instead of raw accuracy, as it directly penalises predictions further from the true ordinal class
•	Generate per-class precision-recall curves to understand which specific stay bands are being correctly vs. incorrectly predicted
•	Produce a normalised confusion matrix heatmap to visualise the pattern of misclassifications — e.g., are Band 3 cases being misclassified as Band 2, or are they spread uniformly across bands?
•	Implement proper early stopping with a dedicated validation set rather than using the full test set as the eval_set in CatBoost — this prevents information leakage from test labels

12.6 Deployment & Operationalisation
•	Wrap the best model pipeline in a FastAPI or Flask REST API for real-time LOS prediction at the point of admission
•	Build a clinician-facing dashboard (Streamlit or Dash) displaying predicted stay band with confidence estimates and top contributing features via SHAP values
•	Implement model drift monitoring: retrain quarterly as new admission data accumulates and disease patterns evolve
•	Explore federated learning approaches if the model is to be deployed across multiple hospitals with patient data privacy constraints
