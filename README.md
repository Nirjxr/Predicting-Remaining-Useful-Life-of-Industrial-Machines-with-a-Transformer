# Predicting Remaining Useful Life of Industrial Machines with a Transformer

**Course:** M507 – Methods of Prediction  
**Project:** Individual Project  
**Dataset:** NASA C-MAPSS turbofan engine degradation dataset – FD001

## Overview

This project develops a deep-learning pipeline to estimate the **Remaining Useful Life (RUL)** of an industrial machine from recent sensor measurements.

The project uses the NASA C-MAPSS FD001 dataset, which contains simulated run-to-failure data for turbofan engines. A Transformer encoder learns patterns across a sequence of sensor readings and predicts how many operating cycles remain before failure.

The business scenario considers how a similar approach could support predictive maintenance for **KSB SE & Co. KGaA**. KSB Guard already monitors pump data such as vibration and temperature. A future model trained on real pump histories and service records could help maintenance teams plan interventions before failures occur.

> **Important:** FD001 contains simulated turbofan-engine data, not KSB pump data. The project demonstrates a transferable modelling pipeline; its numerical results should not be interpreted as validated pump predictions.

## Project objectives

- Explore and prepare multivariate time-series sensor data.
- Formulate RUL prediction as a supervised regression problem.
- Build sliding windows from each engine's sensor history.
- Train a Transformer encoder to predict RUL.
- Compare the Transformer with LSTM and MLP baselines.
- Evaluate the final model on the unseen test set.
- Investigate feature importance and attention patterns.
- Discuss limitations and possible industrial use.

## Dataset

The project uses the **FD001 subset** of NASA's C-MAPSS dataset.

The dataset includes:
- Engine operating-cycle information.
- Three operating-setting measurements.
- 21 sensor measurements.
- Training trajectories that run until failure.
- Test trajectories that stop before failure.
- A separate file containing the true RUL values for the test engines.

Place the following files in the project data directory:

```text
train_FD001.csv
test_FD001.csv
RUL_FD001.csv
```

The notebook currently reads the files from the working directory (`D = ''`). If you store them in a separate folder, update `D` to that folder path.

## Methodology

### 1. Exploratory data analysis

The notebook examines engine lifetimes, sensor variation and correlations with RUL. It identifies constant or near-constant inputs that do not provide useful predictive information.

### 2. Preprocessing and feature engineering

- Split training data by engine into training and validation groups to avoid mixing windows from the same engine across the two sets.
- Remove operating settings and sensors with near-zero variation.
- Cap the RUL target at **125 cycles**.
- Create sliding windows of **50 cycles**.
- Pad histories shorter than 50 cycles using the first available reading.
- Fit Min-Max scaling on the training data and apply the fitted scaler to validation and test data.

### 3. Transformer model

The selected Transformer uses:
- A dense projection of sensor inputs to 64 dimensions.
- Sinusoidal positional encoding.
- One Transformer encoder block.
- Four attention heads.
- A feed-forward network.
- Residual connections, layer normalisation and dropout.
- Global average pooling and a regression output layer.

The model is trained with mean squared error and the Adam optimiser. Early stopping and learning-rate reduction are used during training.

### 4. Baseline comparison and experiments

The notebook compares the Transformer with:
- An LSTM model.
- An MLP using flattened input windows.

It also evaluates alternative preprocessing choices, window lengths, positional encoding, attention-head counts, encoder depth, dropout and learning rates.

### 5. Evaluation and explainability

Evaluation includes:
- RMSE (Root Mean Squared Error).
- MAE (Mean Absolute Error).
- R².
- The asymmetric NASA scoring function.

The explainability section uses permutation feature importance and attention scores to inspect which sensor inputs and time steps contribute to predictions.

## Main results

The notebook reports approximately the following results on the unseen FD001 test set:

| Evaluation target | RMSE | MAE | R² |
|---|---:|---:|---:|
| Original test RUL | 15 cycles | 11.3 cycles | 0.87 |
| RUL capped at 125 cycles | 14 cycles | 10.2 cycles | 0.88 |

The Transformer contains approximately **38,657 trainable parameters**.

The experiments indicate that sensor scaling and the RUL cap have a substantial effect on performance. The Transformer, LSTM and MLP baselines perform similarly on FD001, so the results do not establish that the Transformer is universally superior.

## Repository structure

A suggested layout is:

```text
project/
├── M507_RUL_Transformer_final.html
├── README.md
└── data/
    ├── train_FD001.csv
    ├── test_FD001.csv
    └── RUL_FD001.csv
```

The main project notebook is available as an HTML export. If you also have the original `.ipynb` notebook, you can include it in the repository to make the code easier to rerun and edit.

## Requirements

The notebook uses Python and the following libraries:

- NumPy
- pandas
- Matplotlib
- TensorFlow / Keras
- scikit-learn

Install the dependencies with:

```bash
pip install numpy pandas matplotlib tensorflow scikit-learn jupyter
```

## How to run

1. Clone or download this repository.
2. Download the NASA C-MAPSS dataset and locate the three FD001 files.
3. Put the CSV files in the project directory or in a `data/` folder.
4. If using a `data/` folder, update the notebook's `D` variable to the folder path (for example, `D = 'data/'`).
5. Open the notebook in Jupyter and run the cells in order.

The final test evaluation is performed after selecting the model and preprocessing pipeline using the training/validation data.

## Business relevance and limitations

A similar system could help an industrial service provider plan maintenance, prepare spare parts and reduce unplanned downtime. Before any real deployment, the approach would need to be retrained and validated using actual pump histories, sensor readings and repair records.

Key limitations:
- FD001 is simulated turbofan data, not real pump data.
- FD001 represents a single operating condition and a single fault mode.
- The dataset contains only 100 training engines.
- The model produces a point estimate rather than a prediction interval.
- The Transformer does not clearly outperform the simpler baselines on this subset.

**Recommendation:** Treat this as a proof of concept. Validate it on real industrial pump data, assess late-prediction risk, and use predictions as decision support for maintenance engineers rather than as an independent maintenance decision.

## Author

**Nirjar Dipakbhai Baladha**

## GitHub

[Predicting Remaining Useful Life of Industrial Machines with a Transformer](https://github.com/Nirjxr/Predicting-Remaining-Useful-Life-of-Industrial-Machines-with-a-Transformer)
