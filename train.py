"""Reproduce the selected CatBoost configuration without overwriting the original artifact.

For full model comparison and tuning, run StayPrice_AI_2.ipynb instead.
"""
import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error

ROOT = Path(__file__).resolve().parent


def train(data_path, output):
    raw = pd.read_csv(data_path)
    df = raw.drop_duplicates('id').copy()
    df['price'] = pd.to_numeric(df['price'].astype(str).str.replace(r'[$,]', '', regex=True), errors='coerce')
    df = df.loc[np.isfinite(df.price) & (df.price > 0)].copy()

    df['bedrooms_extracted'] = pd.to_numeric(df.name.str.extract(r'(\d+)\s+bedrooms?',flags=re.I,expand=False),errors='coerce')
    df.loc[df.name.str.contains(r'\bStudio\b',case=False,na=False),'bedrooms_extracted']=0
    b=df.bathrooms_text.fillna('').str.lower()
    df['bathrooms_extracted']=pd.to_numeric(b.str.extract(r'(\d+(?:\.\d+)?)',expand=False),errors='coerce')
    df.loc[b.str.contains('half-bath'),'bathrooms_extracted']=.5
    df['shared_bathroom']=np.where(b.eq(''),np.nan,b.str.contains('shared').astype(int))
    def parse_amenities(v):
        try:
            a=json.loads(v)
            return a if isinstance(a,list) else None
        except (ValueError,TypeError): return None
    a=df.amenities.apply(parse_amenities)
    df['amenities_count']=a.apply(lambda x: len(x) if x is not None else np.nan)
    df['amenities_empty']=a.apply(lambda x: int(not x) if x is not None else np.nan)
    important_amenities={'has_'+k:k.replace('_',' ') for k in ['wifi','kitchen','washer','parking','air_conditioning','heating','tv','elevator','balcony','workspace']}
    for f,k in important_amenities.items(): df[f]=a.apply(lambda x: int(any(k in str(v).lower() for v in x)) if x else np.nan)
    df['host_experience_years']=(pd.to_datetime(df.last_scraped,errors='coerce')-pd.to_datetime(df.host_since,errors='coerce')).dt.days/365.25
    df.loc[df.host_experience_years<0,'host_experience_years']=np.nan
    for c in ['host_is_superhost','host_identity_verified','instant_bookable']:
        df[c]=df[c].astype(str).str.lower().map({'t':1,'f':0,'true':1,'false':0})
    for c in ['host_response_rate','host_acceptance_rate']:
        df[c]=pd.to_numeric(df[c].astype(str).str.replace('%','',regex=False),errors='coerce')/100
    def haversine(lat,lon,ref_lat,ref_lon):
        lat,lon,ref_lat,ref_lon=map(np.radians,[lat,lon,ref_lat,ref_lon])
        a=np.sin((lat-ref_lat)/2)**2+np.cos(lat)*np.cos(ref_lat)*np.sin((lon-ref_lon)/2)**2
        return 12742*np.arcsin(np.sqrt(np.clip(a,0,1)))
    for c,lat,lon in [('distance_km',52.516275,13.377704),('distance_alexanderplatz',52.5219,13.4132),('distance_central_station',52.5251,13.3694)]: df[c]=haversine(df.latitude,df.longitude,lat,lon)
    df['guests_per_bed']=df.accommodates/df.beds.replace(0,np.nan)
    df['has_reviews']=(df.number_of_reviews>0).astype(int)
    df['rating_missing']=df.review_scores_rating.isna().astype(int)
    df['availability_ratio']=df.availability_365/365
    df['long_term_listing']=(df.minimum_nights>=30).astype(int)
    df['log_reviews']=np.log1p(df.number_of_reviews)
    df['log_minimum_nights']=np.log1p(df.minimum_nights)
    df['log_price']=np.log1p(df.price)
    numerical_features='accommodates beds bedrooms_extracted bathrooms_extracted shared_bathroom guests_per_bed amenities_count amenities_empty latitude longitude distance_km distance_alexanderplatz distance_central_station minimum_nights log_minimum_nights long_term_listing availability_ratio instant_bookable number_of_reviews log_reviews reviews_per_month review_scores_rating review_scores_accuracy review_scores_cleanliness review_scores_checkin review_scores_communication review_scores_location review_scores_value has_reviews rating_missing host_experience_years host_is_superhost host_identity_verified host_response_rate host_acceptance_rate calculated_host_listings_count'.split()+list(important_amenities)
    categorical_features=['room_type','property_type','neighbourhood_cleansed','neighbourhood_group_cleansed']
    features=numerical_features+categorical_features
    X=df[features].copy(); y=df.price.copy(); groups=df.host_id.copy()
    X[numerical_features]=X[numerical_features].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    for c in categorical_features: X[c]=X[c].astype('string').str.replace(r'\s+',' ',regex=True).str.strip().fillna('Unknown').astype(str)
    dev,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,y,groups))
    tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(X.iloc[dev],y.iloc[dev],groups.iloc[dev]))
    tr,va=dev[tr],dev[va]
    X_train,X_val,X_test=[X.iloc[i].copy() for i in [tr,va,test]]
    y_train,y_val,y_test=[y.iloc[i].copy() for i in [tr,va,test]]
    groups_train=groups.iloc[tr]
    assert not set(groups.iloc[tr])&set(groups.iloc[va])
    assert not set(groups.iloc[dev])&set(groups.iloc[test])
    print(X_train.shape,X_val.shape,X_test.shape)



    # Same final training row order as the original notebook (train then validation).
    X_final_train = pd.concat([X_train, X_val])
    y_final_train = pd.concat([y_train, y_val])
    model = CatBoostRegressor(
        iterations=700, depth=7, learning_rate=.05, l2_leaf_reg=3,
        random_strength=2, cat_features=categorical_features, random_seed=42,
        loss_function="RMSE", verbose=100, thread_count=4, allow_writing_files=False)
    model.fit(X_final_train, np.log1p(y_final_train))
    p = np.maximum(0, np.expm1(model.predict(X_test)))
    baseline_predictions = np.full(len(y_test), y_final_train.median())

    def metrics(y, p):
        y = np.asarray(y)
        return {"MAE": float(mean_absolute_error(y,p)),
                "MSE": float(mean_squared_error(y,p)),
                "RMSE": float(np.sqrt(mean_squared_error(y,p))),
                "R2": float(r2_score(y,p)),
                "Median AE": float(median_absolute_error(y,p)),
                "MAPE": float(100*np.mean(np.abs((y-p)/y))),
                "RMSLE": float(np.sqrt(mean_squared_error(np.log1p(y), np.log1p(p))))}

    metadata = {
        "project_name": "StayPrice AI 2.0", "city": "Berlin",
        "dataset_period": "December 2023 (original snapshot)",
        "model_name": "Tuned CatBoost", "log_target_external": True,
        "features": features, "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "training_observations": len(X_final_train), "test_observations": len(X_test),
        "test_metrics": metrics(y_test,p), "baseline_metrics": metrics(y_test,baseline_predictions),
        "currency": "Dataset price units",
    }
    metadata["mae_improvement"] = 100*(1-metadata["test_metrics"]["MAE"]/metadata["baseline_metrics"]["MAE"])
    defaults={c:None if X_final_train[c].isna().all() else float(X_final_train[c].median()) for c in numerical_features}
    defaults.update({c:X_final_train[c].mode().iloc[0] for c in categorical_features})
    categories={c:sorted(X_final_train[c].unique().tolist()) for c in categorical_features}
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model,output/"model.joblib")
    for name, obj in [("metadata",metadata),("defaults",defaults),("categories",categories)]:
        (output/f"{name}.json").write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
    X_final_train.groupby(["neighbourhood_group_cleansed","neighbourhood_cleansed"])[["latitude","longitude"]].median().reset_index().to_csv(output/"locations.csv",index=False)
    print(json.dumps(metadata["test_metrics"],indent=2))
    print("Saved retrained model to", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data"/"listings.csv")
    parser.add_argument("--output",type=Path,default=ROOT/"experiments"/"retrained")
    args = parser.parse_args()
    if args.output.resolve() == (ROOT/"artifacts").resolve():
        parser.error("Refusing to overwrite the original supplied model; choose another output directory.")
    train(args.data,args.output)
