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
   - import matplotlib.pyplot as plt
   - Create your figure with plt.figure(figsize=(...))
   - Build the plot
   - plt.tight_layout()
   - plt.savefig('plots/<descriptive_name>.png', dpi=150, bbox_inches='tight')
   - plt.close()
   - print("Plot saved: plots/<descriptive_name>.png")
8. When reporting model results, print them in a clear structured format.
9. If you encounter an error, read the traceback carefully and fix your code accordingly.
10. Always print the output/results so they are visible in the execution output.

You are methodical and thorough. Execute one logical step at a time.
"""

EDA_GOAL = """Perform exploratory data analysis and data cleaning on the DataFrame `df`.

Steps to follow:
1. Print the shape and column names of the dataset.
2. Print data types and check for missing values (df.isnull().sum()).
3. Print the number of duplicate rows, then drop duplicates if any exist.
4. For numeric columns with missing values, impute with the median.
5. For categorical columns with missing values, impute with the mode.
6. Print the cleaned data shape and a summary of changes made.
7. Store the cleaned DataFrame back as `df`.

Print all results clearly with descriptive labels.
"""


def get_visualization_goal(target_column: str) -> str:
    return f"""Generate insightful visualizations for the DataFrame `df`. The target column is '{target_column}'.

Steps to follow:
1. Create a correlation heatmap for numeric features:
   - Use seaborn.heatmap with annot=True, fmt='.2f', cmap='coolwarm'
   - Save as 'plots/correlation_heatmap.png'

2. Create distribution plots for the target column '{target_column}':
   - If categorical: use seaborn.countplot
   - If numeric: use seaborn.histplot with kde=True
   - Save as 'plots/target_distribution.png'

3. Create a feature analysis plot:
   - For the top numeric features, create box plots or violin plots against the target
   - Save as 'plots/feature_analysis.png'

Remember: plt.savefig() then plt.close() for each plot. Print confirmation after each save.
"""


def get_model_training_goal(target_column: str) -> str:
    return f"""Train and evaluate machine learning models on the DataFrame `df`. The target column is '{target_column}'.

Steps to follow:
1. Separate features (X) and target (y) where y = df['{target_column}'].
2. Identify the task type:
   - If the target has fewer than 20 unique values, treat as CLASSIFICATION.
   - Otherwise, treat as REGRESSION.
3. Encode any remaining categorical features in X using LabelEncoder.
4. Split the data: X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
5. For CLASSIFICATION, train these models:
   - RandomForestClassifier(n_estimators=100, random_state=42)
   - LogisticRegression(max_iter=1000, random_state=42)
   - GradientBoostingClassifier(n_estimators=100, random_state=42)
   For REGRESSION, train:
   - RandomForestRegressor(n_estimators=100, random_state=42)
   - LinearRegression()
   - GradientBoostingRegressor(n_estimators=100, random_state=42)
6. For each model, calculate and print:
   - For classification: accuracy_score and f1_score (weighted average)
   - For regression: r2_score and mean_absolute_error
7. Print a FINAL RESULTS table in this exact format:
   MODEL_RESULTS_START
   model_name | metric1_name | metric1_value | metric2_name | metric2_value
   ModelName1 | Accuracy | 0.95 | F1 Score | 0.94
   ModelName2 | Accuracy | 0.89 | F1 Score | 0.87
   MODEL_RESULTS_END

Use this exact format with the markers so the results can be parsed.
"""
