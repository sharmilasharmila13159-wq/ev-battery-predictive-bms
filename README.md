\# Predictive Battery Management System for EV Battery Degradation



Final-year team project at Panimalar Engineering College (B.E. ECE).

A predictive battery management system that monitors lithium-ion battery voltage, current and temperature and uses machine learning to estimate State of Charge (SoC), moving beyond fixed-threshold protection.



\## System idea

Measure → Analyse → Predict → Warn → Protect



\- ESP32 reads battery voltage, current and temperature from sensors

\- A machine-learning model estimates SoC from these parameters

\- The estimated SoC and measured values are used to spot abnormal behaviour and raise early warnings



\## Results (SoC estimation, test data)

| Metric | Value |

|--------|-------|

| MAE | 8.95 |

| RMSE | 11.56 |

| R² | 0.7501 |



\## Model

\- Model used: Random Forest Regressor

\- Dataset: \[write the dataset name and source]

\- Input features: voltage, current, temperature

\- Target: State of Charge



\## Status

\- Done: SoC estimation model trained and evaluated

\- Future work: real-time validation with live sensor data, State of Health and degradation prediction, full implementation on ESP32



\## Run the model

1\. Put the dataset CSV in the `data/` folder and set the file and column names at the top of `train\_soc\_model.py`

2\. `pip install -r requirements.txt`

3\. `python train\_soc\_model.py`



The script prints MAE, RMSE and R², and saves the actual-vs-predicted plot as `soc\_comparison.png`.



\## My contribution

This was a team project with three student members under faculty guidance. My work included:

\- Preparing and cleaning the battery dataset and selecting the input features (voltage, current, temperature)

\- Training and evaluating the Random Forest SoC model using MAE, RMSE and R²

\- Contributing to the system design and writing of the conference paper

