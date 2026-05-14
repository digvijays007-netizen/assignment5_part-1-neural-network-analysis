# Part 1: Neural Network Fundamentals and Training Behavior Analysis

## Dataset source
Shared Google Drive folder: https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing

Raw dataset files are intentionally not included in this repository, per submission instructions. Place `customer_churn_nn.csv` in a local `data/` folder before running the notebook.

## Problem overview
This project builds a supervised neural-network classifier to predict customer churn. The dataset contains structured customer attributes such as region, plan, contract, payment method, tenure, monthly charges, support tickets, satisfaction score, autopay status, referral count, and the target variable `churn`.

## Dataset understanding
- Rows: 2000
- Columns: 17
- Target: `churn`, a binary label where 1 indicates churn and 0 indicates non-churn.
- Input features: categorical customer profile fields and numerical behavioral/payment fields.
- Missing values: 0
- Target distribution:

|   churn |   count |
|--------:|--------:|
|       0 |    1969 |
|       1 |      31 |

## Preprocessing approach
1. Dropped `customer_id` because it is an identifier, not a predictive feature.
2. One-hot encoded categorical columns: region, plan_type, contract_type, payment_method.
3. Scaled numerical columns using `StandardScaler`.
4. Split data into stratified train/test sets with an 80/20 ratio.

## Model approach
A feed-forward neural network was trained using scikit-learn's `MLPClassifier`, which follows the same core learning flow as a dense neural network: forward pass, loss calculation, backpropagation, and parameter updates. Binary cross-entropy/log loss is used for classification behavior.

## Experiment results

| experiment   | hidden_layers   |   learning_rate |   batch_size |   epochs | activation   |   train_accuracy |   test_accuracy |   test_log_loss |
|:-------------|:----------------|----------------:|-------------:|---------:|:-------------|-----------------:|----------------:|----------------:|
| E1 baseline  | (32,)           |           0.001 |           32 |       80 | relu         |           0.9844 |           0.985 |          0.1824 |
| E2 deeper    | (64, 32)        |           0.001 |           32 |       80 | relu         |           0.9844 |           0.985 |          0.0879 |
| E3 tanh lr   | (32,)           |           0.005 |           64 |      100 | tanh         |           0.9844 |           0.985 |          0.0805 |

The best test accuracy was **0.9850** from **E1 baseline**. See `results/evaluation_outputs.png` for the confusion matrix and `results/model_comparison_table.csv` for experiment details.

## Reflection
**Weights and biases:** Weights control the strength and direction of each input signal. Biases shift the activation so the model can learn flexible decision boundaries even when input values are near zero.

**Activation functions:** Without activation functions, stacked layers collapse into a single linear transformation. Activations such as ReLU or tanh allow the network to learn non-linear relationships.

**Learning rate:** If the learning rate is too high, training may become unstable and skip good solutions. If it is too low, learning becomes slow and may stop before reaching a useful minimum.

**Underfitting/overfitting:** The train and test accuracies are close in the experiments, so there is no strong sign of overfitting. If both scores were low, the model would be underfitting; if training accuracy was much higher than testing accuracy, it would be overfitting.

## Repository structure
```
part-1-neural-network-analysis/
├── README.md
├── notebook.ipynb
├── requirements.txt
└── results/
    ├── model_comparison_table.csv
    ├── model_comparison_table.png
    └── evaluation_outputs.png
```
