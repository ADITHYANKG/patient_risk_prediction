## 1 .With 10:1 ration no sample_pos_wieght
![alt text](image.png)



## 2 .with Adding the the count features  also 10:1 undersampling
- N_ICD_CODES -number of ICD codes in record
- N_DRG_CODES
- N_CCSR_GROUPS


![![alt text](image-2.png)](image-1.png)
  - ✅ Precision improved (~1.07% → ~1.43%)

  - ❌ Recall dropped (~7.2% → ~3.0%)

## 3. With scale_pos_weight 
  - neg = (y_train == 0).sum()
  - pos = (y_train == 1).sum()

lgb_clf = lgb.LGBMClassifier(
    n_estimators=2000,
    learning_rate=0.03,
    num_leaves=64,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=np.sqrt(neg/pos),
    random_state=42,
    metric='auc'
)



<img src="image-3.png" width="600" height="300">

<img src="image-4.png" width="600" height="300">

## 4. With Feature Trends (with scale_pos_weight)


Addded 
![alt text](image-6.png)

![alt text](image-5.png)

* FINAL RESULTS (OPTIMIZED THRESHOLD)

- F1 Score:      0.020059 
- Precision:     0.012286
- Recall:        0.054613
- Accuracy:      0.985468
- ROC AUC:       0.642073


## 5. With Feature Trends (undersampling 50:1)

![alt text](image-7.png)

- F1 Score:      0.018237
- Precision:     0.011352
- Recall:        0.046338
- Accuracy:      0.986412
- ROC AUC:       0.639010