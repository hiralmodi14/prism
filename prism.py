import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.utils.multiclass import type_of_target
#import classification model
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier,VotingClassifier
#import regression model
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor,VotingRegressor
from sklearn.utils.multiclass import type_of_target
from sklearn.model_selection import StratifiedKFold,KFold,cross_val_score
from sklearn.compose import make_column_selector as selector

def auto_train_model(df,target):
    if(df[target].isna().sum()>0):
        print(f"missing values in {target}:", df[target].isna().sum())
        #f string is used here as if we dont put curly brackets around target then how will the user know which is the target input so we used this
        df=df.dropna(subset=[target])
        target=df[target] #we write this again to print the new target value after removing the missing values 
        print("missing values removed successfully")
    else:
        print(f"no missing values in {target} ")
    y= df[target]
    X=df.drop(columns=[target])
    total_rows=len(df)
    structural_clean_cols=[]
    for col in X.columns:
        if X[col].dtype in['int64','float64'] and X[col].nunique()==total_rows: #Check if column is numeric
                                                                        #Check if every value is unique
            continue
        if X[col].dtype in['object','str','category'] and X[col].nunique()>(total_rows*0.5):#Check categorical columns
            #If too many unique values exist, skip it
            continue
    #we use if statement here because ya to yeh ya yeh ya yeh not vompulsory that any one condution sholud compulsory be true so at the end if no condition is true then it will append
        if X[col].dtype in ['int64','float64'] and len(X[col].value_counts())>0: #If 99% rows contain same value, column has almost no information.
            if X[col].value_counts(normalize=True).iloc[0]>0.99:
                continue
        structural_clean_cols.append(col)

    X=X[structural_clean_cols].copy()
    for col in list(X.columns):
        #checking all the columns in new data copy we will use copy here because by chance if need old data back
        if col not in X.columns:
            continue
        #if like junk column doesnt exist then it is already skipped otherwise it will skip 
        missing_pct= X[col].isnull().mean() # to find the percentage of missing values

        if missing_pct>0:
            #here if missing values will be grater than zero then we will check for more than 5% or less than 50%
            # if less than 5% then we will drop only the specific rows where the values are missing
            # if more than 5% and less than 50% then we will use imuputor and add missing values in rows
            # if more than 50% then we will drop the column
            # if more than or equal to 99% then we will print error
            if missing_pct>0.50:
                print(f"Automatically dropping column '{col}'due to extreme missing values: dropping faulty rows")
                X = X.drop(columns=[col])
            elif missing_pct<0.05:
                print(f"low missing({missing_pct:.2%}) in '{col}':dropping faulty rows.")
                X = X.dropna+++      (subset=[col])
                y=y.loc[X.index]#keep y perfectly synchronized
            else:
                print(f"medium missing ({missing_pct :.2%})in '{col}': retaining column for imputer lane.")

        # circuit breaker check - if all features will be unique so in that case it will raise error
            if X.shape[1]==0:
                raise ValueError(
                    "Seek Automated Training Aborted: All feature columns were dropped! "
                    "This happens if your dataset columns are entirely composed of unique IDs, "
                    "high-cardinality metadata, constants, or contain >50% missing values."
            )   
        
        #detect model type
    target_type =type_of_target(y)
    if target_type in("binary","multiclass"):
        problem_type="classification"
        metric="accuracy"
        lr = LogisticRegression(max_iter=1000, random_state=42)
        rf = RandomForestClassifier(random_state=42)
        gb = HistGradientBoostingClassifier(random_state=42)

        models_pool={  #combinaions of model
            "Logistic Regression":lr,
            "Random Forest Classifier": rf,
            "Gradient Boosting Classifier":gb,
            "Seek Voting Ensemble":VotingClassifier(
                estimators=[('lr',lr),('rf',rf),('gb',gb)],
                voting='soft'
            )    
        }
    elif target_type == "continuous":
        problem_type="regression"
        metric="r2"
        lin = LinearRegression()
        rf = RandomForestRegressor(random_state=42)
        gb = HistGradientBoostingRegressor(random_state=42)
        
        models_pool= {  #combinaions of model
            "Linear Regression":lin,
            "Random Forest Regressor": rf,
            "Gradient Boosting Regressor":gb,
            "Seek Voting Ensemble":VotingRegressor(
                estimators=[('lin',lin),('rf',rf),('gb',gb)],
                voting='soft'
            )        
        }
    else:
        raise ValueError(
            f"Unsupported target type:{target_type}"
        )
    print(f"Seek: Detected a [{problem_type}] Problem!")
    print("Final Necessary Column(X) for Prediction") # use to print final features after cleaning the data 
    print(list(X.columns))
    print(f"{'Machine Learning Model':<30}|{'CV Mean Evaluation Score(' + metric +')':<18}")
    
    #preprocessing path
    categorical_feature_selector=selector(dtype_include=['str','object','category'])
    numerical_feature_selector= selector(dtype_exclude=['str','object','category'])
    categorical_feature = categorical_feature_selector(X)
    numerical_feature = numerical_feature_selector(X)

    active_preprocessor=[]#tells which preprocessor is active
    if len(numerical_feature)>0:
        numerical_preprocessor = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler',StandardScaler())
        ])
        active_preprocessor.append(('num', numerical_preprocessor,numerical_feature))
        print(f"Numerical feature:{numerical_feature}")

    if len(categorical_feature)>0:
        categorical_preprocessor=Pipeline(steps=[
            ('imputer',SimpleImputer(strategy='constant',fill_value='unknown')),
            ('encoder',OneHotEncoder(handle_unknown='ignore',sparse_output=False))
        ])
        active_preprocessor.append(('cat',categorical_preprocessor,categorical_feature))
        print(f"categorical features:{categorical_feature}")

        print("---------------------------------------------------------------")
        preprocessor=ColumnTransformer(transformers= active_preprocessor)

    # cross validation

    result=[]
    cv_strategy=(
        StratifiedKFold(n_splits=5,shuffle= True,random_state=42)#used for classification
        if problem_type=="classification"
        else KFold(n_splits=5, shuffle=True,random_state=42)
    )
    for name,model in models_pool.items():#use loop because one model can enetr in pipeline at a time
        main_pipeline= Pipeline(steps=[
            ('preprocessor',preprocessor),
            ('model',model)
        ])
        try:
            cv_score= cross_val_score( #use to store cross validation score
                main_pipeline,X,y,
                cv=cv_strategy, #tells the problem type
                scoring=metric, # tells accuracy
                n_jobs=-1 #used all cpu cores
            )
            mean_score=np.mean(cv_score)
            print(f"{name:<30}| {mean_score:<18.4f}") #used for average score
            
            result.append({
                "Model":name, 
                "Score":mean_score
            })
        except Exception as e:
            print(f"{name:<30}|Failed Training:{e}")#less than 30 for left alginment and failed training iss error message

    if not result:# if all models fail then thi eror will come
        raise RuntimeError("All models in the pool failed cross-validation training layouts.")
    results_df=pd.DataFrame(result)
    results_df=results_df.sort_values(by="Score",ascending=False)

    best_model= results_df.iloc[0]["Model"]
    best_score= results_df.iloc[0]["Score"]
    return results_df,best_model,best_score