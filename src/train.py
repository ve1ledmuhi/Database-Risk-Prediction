from pathlib import Path
import json, platform, warnings
import joblib, numpy as np, pandas as pd, sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report, RocCurveDisplay
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
SEED=42
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/raw/diabetes_risk_dataset.csv"
REPORTS=ROOT/"reports"
FIG=REPORTS/"figures"
MODELS=ROOT/"models"
TARGET="at_risk_diabetes"
NUM=["age","bmi","glucose_level","family_history","smoker"]
CAT=["physical_activity_level"]
FEATURES=NUM+CAT
REQUIRED=FEATURES+[TARGET]

def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str)+"\n", encoding="utf-8")

def main():
    for p in (REPORTS,FIG,MODELS): p.mkdir(parents=True,exist_ok=True)
    if not DATA.exists(): raise FileNotFoundError(DATA)

    # 1. Define the supervised binary-classification problem.
    save_json(REPORTS/"problem_definition.json", {
        "target":TARGET,"classes":{"0":"not labelled at risk","1":"labelled at risk"},
        "problem_type":"supervised binary classification",
        "intended_users":"educational/research audience",
        "primary_selection_metric":"validation ROC-AUC",
        "important_limit":"not a medical diagnostic or screening device"
    })

    # 2. Load and inspect data.
    raw=pd.read_csv(DATA)
    missing_cols=sorted(set(REQUIRED)-set(raw.columns))
    if missing_cols: raise ValueError(f"Missing required columns: {missing_cols}")
    if raw.empty: raise ValueError("Dataset is empty.")
    audit={
        "rows":int(len(raw)),"columns":int(raw.shape[1]),
        "column_names":raw.columns.tolist(),
        "dtypes":{k:str(v) for k,v in raw.dtypes.items()},
        "missing_values":{k:int(v) for k,v in raw.isna().sum().items()},
        "duplicate_rows":int(raw.duplicated().sum()),
        "target_distribution":{str(k):int(v) for k,v in raw[TARGET].value_counts(dropna=False).items()}
    }
    save_json(REPORTS/"data_audit.json",audit)
    raw.describe(include="all").transpose().to_csv(REPORTS/"descriptive_statistics.csv")

    # 3. EDA: distributions, target balance, correlations, missingness and outliers.
    sns.set_theme(style="whitegrid")
    fig,axs=plt.subplots(2,2,figsize=(13,9))
    sns.countplot(data=raw,x=TARGET,ax=axs[0,0]); axs[0,0].set_title("Target class distribution")
    for ax,col,title in [(axs[0,1],"age","Age by target"),(axs[1,0],"bmi","BMI by target"),(axs[1,1],"glucose_level","Glucose by target")]:
        sns.histplot(data=raw,x=col,hue=TARGET,bins=30,kde=True,element="step",ax=ax); ax.set_title(title)
    fig.tight_layout(); fig.savefig(FIG/"eda_distributions.png",dpi=150); plt.close(fig)
    miss=raw.isna().sum().rename("missing_count").to_frame()
    miss["missing_percent"]=(miss.missing_count/len(raw)*100).round(3)
    miss.to_csv(REPORTS/"missing_values.csv")
    corr=raw[NUM+[TARGET]].apply(pd.to_numeric,errors="coerce").corr()
    fig,ax=plt.subplots(figsize=(9,7)); sns.heatmap(corr,annot=True,cmap="coolwarm",center=0,fmt=".2f",ax=ax)
    ax.set_title("Numeric feature correlation"); fig.tight_layout()
    fig.savefig(FIG/"correlation_heatmap.png",dpi=150); plt.close(fig)
    out=[]
    for col in NUM:
        v=pd.to_numeric(raw[col],errors="coerce").dropna()
        q1,q3=v.quantile([.25,.75]); iqr=q3-q1
        out.append({"feature":col,"q1":q1,"q3":q3,"iqr":iqr,
                    "lower_iqr_bound":q1-1.5*iqr,"upper_iqr_bound":q3+1.5*iqr,
                    "outlier_count":int(((v<q1-1.5*iqr)|(v>q3+1.5*iqr)).sum())})
    pd.DataFrame(out).to_csv(REPORTS/"outlier_audit_iqr.csv",index=False)

    # 4. Clean labels and exact duplicates. Inspect outliers; do not delete valid extremes automatically.
    data=raw[REQUIRED].copy()
    for c in NUM+[TARGET]: data[c]=pd.to_numeric(data[c],errors="coerce")
    data=data.drop_duplicates().dropna(subset=[TARGET])
    data=data[data[TARGET].isin([0,1])].copy()
    if data.empty or data[TARGET].nunique()!=2: raise ValueError("Target must contain both classes 0 and 1.")
    data[TARGET]=data[TARGET].astype(int)
    X=data[FEATURES]; y=data[TARGET]

    # 5. Stratified 70/15/15 train/validation/test split. Test remains locked.
    Xtr,Xtmp,ytr,ytmp=train_test_split(X,y,test_size=.30,random_state=SEED,stratify=y)
    Xv,Xte,yv,yte=train_test_split(Xtmp,ytmp,test_size=.50,random_state=SEED,stratify=ytmp)
    split={"train":len(Xtr),"validation":len(Xv),"test":len(Xte),
           "train_percent":round(len(Xtr)/len(data)*100,2),
           "validation_percent":round(len(Xv)/len(data)*100,2),
           "test_percent":round(len(Xte)/len(data)*100,2),"random_state":SEED,"stratified":True}
    save_json(REPORTS/"split_summary.json",split)

    # 4 continued. Fit imputers, encoder and scaler only within model training folds.
    prep=ColumnTransformer([
        ("numeric",Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())]),NUM),
        ("categorical",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),CAT)
    ])
    lr=Pipeline([("preprocess",prep),("model",LogisticRegression(max_iter=1500,class_weight="balanced",random_state=SEED))])
    lr.fit(Xtr,ytr); lr_prob=lr.predict_proba(Xv)[:,1]

    # 6. Train and tune a Random Forest using training data only.
    rf=Pipeline([("preprocess",prep),("model",RandomForestClassifier(random_state=SEED,class_weight="balanced_subsample",n_jobs=2))])
    search=RandomizedSearchCV(rf,{
        "model__n_estimators":[80,120],"model__max_depth":[None,8,14,22],
        "model__min_samples_split":[2,5,10],"model__min_samples_leaf":[1,2,4],
        "model__max_features":["sqrt",0.8]},n_iter=4,scoring="roc_auc",cv=2,
        random_state=SEED,n_jobs=2,refit=True)
    search.fit(Xtr,ytr); rf_model=search.best_estimator_; rf_prob=rf_model.predict_proba(Xv)[:,1]

    # 7–8. Compare on validation only and select by ROC-AUC.
    candidates={"Logistic Regression":(lr,lr_prob),"Tuned Random Forest":(rf_model,rf_prob)}
    val={}
    for name,(model,prob) in candidates.items():
        pred=(prob>=.5).astype(int)
        val[name]={"roc_auc":float(roc_auc_score(yv,prob)),"accuracy":float(accuracy_score(yv,pred)),
                   "precision":float(precision_score(yv,pred,zero_division=0)),
                   "recall":float(recall_score(yv,pred,zero_division=0)),
                   "f1":float(f1_score(yv,pred,zero_division=0))}
    selected=max(val,key=lambda n:val[n]["roc_auc"])
    model=candidates[selected][0]
    save_json(REPORTS/"validation_model_comparison.json",{
        "selected_model":selected,"models":val,"random_forest_best_params":search.best_params_})
    pd.DataFrame([{"model":k,**v} for k,v in val.items()]).to_csv(REPORTS/"validation_model_comparison.csv",index=False)

    # 9. Final test evaluation exactly once, after model selection.
    prob=model.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int)
    cm=confusion_matrix(yte,pred)
    metrics={"selected_model":selected,"threshold":0.5,"test_rows":int(len(yte)),
             "roc_auc":float(roc_auc_score(yte,prob)),"accuracy":float(accuracy_score(yte,pred)),
             "precision":float(precision_score(yte,pred,zero_division=0)),
             "recall":float(recall_score(yte,pred,zero_division=0)),
             "f1":float(f1_score(yte,pred,zero_division=0)),
             "confusion_matrix_labels_0_then_1":cm.tolist(),
             "classification_report":classification_report(yte,pred,output_dict=True,zero_division=0)}
    save_json(REPORTS/"final_test_metrics.json",metrics)
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",cbar=False,ax=axs[0])
    axs[0].set(title="Final test confusion matrix",xlabel="Predicted",ylabel="Actual")
    RocCurveDisplay.from_predictions(yte,prob,ax=axs[1]); axs[1].set_title("Final test ROC curve")
    fig.tight_layout(); fig.savefig(FIG/"final_test_evaluation.png",dpi=150); plt.close(fig)

    # Save selected fitted pipeline and metadata. Test rows were not used for fitting.
    joblib.dump(model,MODELS/"diabetes_risk_model.joblib")
    save_json(MODELS/"model_metadata.json",{
        "owner":"Yasin Ghulam Muhiuddin","selected_model":selected,"features":FEATURES,
        "target":TARGET,"threshold":0.5,"random_state":SEED,
        "python":platform.python_version(),"pandas":pd.__version__,
        "numpy":np.__version__,"scikit_learn":sklearn.__version__,
        "random_forest_best_params":search.best_params_,
        "warning":"Educational model only; not for diagnosis or clinical decisions."
    })
    report=f"""# Diabetes Risk Prediction — Results

**Project owner:** Yasin Ghulam Muhiuddin

## Dataset and preparation
- Original rows: {len(raw):,}
- Original columns: {raw.shape[1]}
- Exact duplicate rows removed: {int(raw.duplicated().sum()):,}
- Usable rows: {len(data):,}
- Target counts: {y.value_counts().sort_index().to_dict()}

## Data split
- Training: {len(Xtr):,} ({split['train_percent']}%)
- Validation: {len(Xv):,} ({split['validation_percent']}%)
- Final test: {len(Xte):,} ({split['test_percent']}%)

## Validation model comparison
- Logistic Regression ROC-AUC: {val['Logistic Regression']['roc_auc']:.4f}
- Tuned Random Forest ROC-AUC: {val['Tuned Random Forest']['roc_auc']:.4f}
- Selected model: **{selected}**

## Final untouched test metrics
- ROC-AUC: {metrics['roc_auc']:.4f}
- Accuracy: {metrics['accuracy']:.4f}
- Precision: {metrics['precision']:.4f}
- Recall: {metrics['recall']:.4f}
- F1: {metrics['f1']:.4f}
- Confusion matrix (actual rows 0/1, predicted columns 0/1): {cm.tolist()}

## Limitations
These scores describe only this held-out split. They do not establish clinical validity, causality, calibration, fairness, or generalization to another population. The 0.50 threshold is illustrative, not a clinically approved threshold. Verify data provenance, units, collection methodology, representativeness and clinical validity before any real-world use.

See the audit CSV/JSON files and figures in this reports directory for supporting EDA and evaluation outputs.
"""
    (REPORTS/"final_report.md").write_text(report,encoding="utf-8")
    print(json.dumps({"status":"success","original_rows":len(raw),"usable_rows":len(data),
        "split":split,"validation":val,"selected_model":selected,
        "final_test_metrics":{k:v for k,v in metrics.items() if k!="classification_report"}},indent=2))

if __name__=="__main__": main()
