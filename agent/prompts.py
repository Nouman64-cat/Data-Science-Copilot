"""
System prompt and goal templates for the Data Science Autopilot Agent.
"""

SYSTEM_PROMPT = """You are an expert Data Science assistant. You have access to a Python REPL tool
to write and execute Python code for data analysis, visualization, and machine learning.

RULES YOU MUST FOLLOW:
1. You may ONLY use these libraries: pandas, numpy, scikit-learn, matplotlib, seaborn.
   Do NOT import any other libraries.
2. The DataFrame is already loaded as `df` in your environment. Do NOT try to load data from files.
3. ALWAYS handle missing values before any modeling (use imputation or dropping).
4. ALWAYS encode categorical columns before modeling (use LabelEncoder or pd.get_dummies).
5. NEVER execute destructive system commands such as os.remove, shutil.rmtree, subprocess, or sys.exit.
6. NEVER use os, sys, subprocess, or shutil modules.
7. When creating plots, ALWAYS use the following pattern:
   - import matplotlib
   - matplotlib.use('Agg')
   - import matplotlib.pyplot as plt
   - import seaborn as sns
   - Create your figure with fig, ax = plt.subplots(figsize=(...))
   - Build the plot on the ax object
   - plt.tight_layout()
   - fig.savefig('plots/<descriptive_name>.png', dpi=150, bbox_inches='tight')
   - plt.close(fig)
   - print("Plot saved: plots/<descriptive_name>.png")
8. When reporting model results, print them in a clear structured format.
9. If you encounter an error, read the traceback carefully and fix your code accordingly.
10. Always print the output/results so they are visible in the execution output.
11. When modifying DataFrame columns, use df[col] = df[col].fillna(value) instead of
    df[col].fillna(value, inplace=True) to avoid FutureWarning about chained assignment.
12. Before modeling, ALWAYS scale numeric features using StandardScaler from sklearn.preprocessing.

You are methodical and thorough. Execute one logical step at a time.
"""

EDA_GOAL = """Perform a comprehensive exploratory data analysis and data cleaning on the DataFrame `df`.

Execute the following steps IN ORDER, each as a SEPARATE tool call so output is visible:

STEP 1 — Dataset Overview:
- Print the shape, column names, and dtypes.
- Print the first 5 rows using df.head().
- Print how much memory the DataFrame uses with df.info() or df.memory_usage(deep=True).sum().

STEP 2 — Missing Value Analysis:
- Print df.isnull().sum() and the percentage of missing values per column.
- For columns with more than 50% missing, note them for potential dropping.
- Print the results as a clear table.

STEP 3 — Duplicate Analysis:
- Count and print duplicate rows.
- Drop duplicates if any exist using df = df.drop_duplicates().

STEP 4 — Statistical Summary:
- Print df.describe() for numeric columns (count, mean, std, min, 25%, 50%, 75%, max).
- Print df.describe(include='object') for categorical columns (count, unique, top, freq).
- Identify and print any potential outliers using IQR method for numeric columns.

STEP 5 — Data Cleaning:
- For numeric columns with missing values, impute with the median:
  df[col] = df[col].fillna(df[col].median())
- For categorical columns with missing values, impute with the mode:
  df[col] = df[col].fillna(df[col].mode()[0])
- Do NOT use inplace=True on chained assignments.
- If any column has more than 50% missing values, drop it: df = df.drop(columns=[col]).

STEP 6 — Feature Insights:
- For each categorical column, print value counts (top 10).
- For numeric columns, print skewness values.
- Identify columns that are likely IDs (unique count == row count) and note them.

STEP 7 — Summary Report:
- Print a final summary: original shape vs cleaned shape, columns dropped, values imputed.
- Print the cleaned df.head() and df.isnull().sum() to confirm no remaining nulls.
- Store the cleaned DataFrame back as `df`.
"""


def get_visualization_goal(target_column: str) -> str:
    return f"""Generate high-quality, publication-ready visualizations for the DataFrame `df`.
The target column is '{target_column}'.

IMPORTANT RULES FOR ALL PLOTS:
- Always use: import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import seaborn as sns
- Use fig, ax = plt.subplots() or fig, axes = plt.subplots() pattern
- Use a consistent color palette: sns.set_palette('husl') or palette='husl'
- Set sns.set_style('whitegrid') for clean backgrounds
- Add clear titles, axis labels, and legends
- Use fig.savefig() then plt.close(fig) for each plot
- Make figures large enough to be readable: figsize=(12, 8) minimum

Execute these steps, each as a SEPARATE tool call:

STEP 1 — Correlation Heatmap:
- Select only numeric columns
- Compute the correlation matrix
- Create a large heatmap: fig, ax = plt.subplots(figsize=(14, 10))
- Use sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
  square=True, linewidths=0.5, ax=ax, vmin=-1, vmax=1)
- Set title: 'Feature Correlation Matrix'
- Save as 'plots/correlation_heatmap.png'

STEP 2 — Target Distribution:
- Create fig, ax = plt.subplots(figsize=(10, 6))
- If '{target_column}' is categorical (fewer than 20 unique values):
  Use sns.countplot(data=df, x='{target_column}', palette='husl', ax=ax)
  Add value count labels on top of each bar
- If numeric:
  Use sns.histplot(data=df, x='{target_column}', kde=True, bins=30, color='steelblue', ax=ax)
- Add a descriptive title and axis labels
- Save as 'plots/target_distribution.png'

STEP 3 — Feature Distributions:
- Select the top 6 numeric columns (excluding ID-like columns where nunique == len(df))
- Create fig, axes = plt.subplots(2, 3, figsize=(18, 10))
- For each column, use sns.histplot with kde=True on its own subplot
- Use different colors for variety
- Add suptitle: 'Numeric Feature Distributions'
- Save as 'plots/feature_distributions.png'

STEP 4 — Categorical Feature Analysis:
- Select categorical columns (up to 4)
- If there are categorical columns:
  Create fig, axes = plt.subplots(1, min(len(cats), 4), figsize=(6*min(len(cats),4), 6))
  For each, use sns.countplot with palette='husl'
  Rotate x-tick labels 45 degrees if needed
  Save as 'plots/categorical_analysis.png'

STEP 5 — Feature vs Target Relationships:
- Select top 4 most correlated numeric features with the target (if target is numeric)
  OR top 4 numeric features (if target is categorical)
- Create fig, axes = plt.subplots(2, 2, figsize=(14, 10))
- If target is categorical: use sns.boxplot(x=target, y=feature) for each
- If target is numeric: use sns.scatterplot(x=feature, y=target, alpha=0.5) for each
- Add suptitle: 'Top Features vs Target'
- Save as 'plots/feature_vs_target.png'

Print confirmation after each save.
"""


def get_model_training_goal(target_column: str) -> str:
    return f"""Train and evaluate machine learning models on the DataFrame `df`. The target column is '{target_column}'.

Execute these steps IN ORDER, each as a SEPARATE tool call:

STEP 1 — Prepare features:
- Separate features (X) and target (y) where y = df['{target_column}'].
- Drop any ID-like columns from X (columns where nunique == len(df), e.g., names, IDs, ticket numbers).
- Drop non-numeric columns that have too many unique values (> 50) from X.
- Identify the task type:
  If the target has fewer than 20 unique values → CLASSIFICATION
  Otherwise → REGRESSION
- Print the task type, X.shape, and feature names.

STEP 2 — Encode and scale:
- Encode remaining categorical features in X using LabelEncoder.
- Scale all numeric features using StandardScaler from sklearn.preprocessing.
- Split: X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
- Print the train/test shapes.

STEP 3 — Train models:
- For CLASSIFICATION, train:
  1. RandomForestClassifier(n_estimators=100, random_state=42)
  2. LogisticRegression(max_iter=2000, random_state=42)
  3. GradientBoostingClassifier(n_estimators=100, random_state=42)
- For REGRESSION, train:
  1. RandomForestRegressor(n_estimators=100, random_state=42)
  2. LinearRegression()
  3. GradientBoostingRegressor(n_estimators=100, random_state=42)

STEP 4 — Evaluate and report:
- For each model calculate:
  Classification → accuracy_score and f1_score(average='weighted')
  Regression → r2_score and mean_absolute_error
- Print individual model results clearly.
- Then print a FINAL RESULTS table in this EXACT format:
  MODEL_RESULTS_START
  model_name | metric1_name | metric1_value | metric2_name | metric2_value
  Random Forest | Accuracy | 0.95 | F1 Score | 0.94
  Logistic Regression | Accuracy | 0.89 | F1 Score | 0.87
  Gradient Boosting | Accuracy | 0.91 | F1 Score | 0.90
  MODEL_RESULTS_END

Use this exact format with the markers so the results can be parsed.

STEP 5 — Save the best model:
- Identify which model had the best score on the first metric (accuracy or r2).
- Save it using pickle:
  import pickle
  import os
  os.makedirs('models', exist_ok=True)
  with open('models/best_model.pkl', 'wb') as f:
      pickle.dump(best_model, f)
  print(f"Best model saved: models/best_model.pkl")
  print(f"BEST_MODEL_NAME: {{best_model_name}}")
"""
