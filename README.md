# First version

- F1-score of 3-class classification, w/ and w/o fusion, 60s window with 30s overlap
```
From 0.71 -> 0.79  (Z-score standarization)
From 0.76 -> 0.81  (Standarization via baseline)
```

- Run the code:
```
python wesad_qrc_par.py ../dataset/WESAD --out LZ --window 60 --overlap 30 --norm baseline --jobs 16 --fusion
python wesad_train.py --features LZ --window 60 --overlap 30
```