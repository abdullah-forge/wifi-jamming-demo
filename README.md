# Wi-Fi jamming detection demo

COMSATS University Islamabad, Lahore Campus, Machine Learning (CSC 354) course project (CEP).

Random Forest and SVM-RBF classifiers for Wi-Fi jamming detection and jammer-type classification on two public testbed
datasets (JamShield, FedJam). The demo only shows windows from recordings / time blocks that were held out of training.

```
pip install -r requirements.txt
python -m streamlit run app.py
```

Models are scikit-learn pickles built with scikit-learn 1.9.1; load them only with that version.
