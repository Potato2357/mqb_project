# mqb_project

## Background

As one of the most lethal form of skin cancer in the US, melanoma has a recorded significant proportion of death coming from recurrent disease, especially with initial presence of early disease stage (I/II), when surgical excision. Therefore, it is essential to understand the clinicopathological factors associated with disease recurrence, so that preventive care (frequent surveillance, neoadjuvant/adjuvant therapy) can be selectively implemented on early stage patients with suspected high recurrence risk.

## Project Description

Our dataset consists of 1,037 melanoma patients enrolled in NYU melanoma study, who were diagnosed with an initial primary of stage I/II/III melanoma, either with recorded disease recurrence or >= 3 years’ follow up, and not treated with neoadjuvant/adjuvant systematic therapy (Immunotherapy, targeted therapy, chemotherapy). Recurrence-free survival is defined as time from initial diagnosis to first locoregional or distant recurrence, or last clinical follow-up if no recurrence event. 16 demographic and clinicopathological variables are collected as covariate predictors for recurrence-free survival.

We will investigate recurrence risk driver covariates in all-stage (1,037 patients) and stage-I (597 patients) settings. We first use supervised machine learning for predictive analysis, and then we use Bayesian Cox Proportional Hazard model as prescriptive analysis to validate feature importance from the machine learning models.

For supervised learning, we used 5 models (neural net cox, random survival forest, xgboost cox, survival svm, and linear cox) split the dataset into 60%/20%/20% for train/validation/test sets with stage stratification and conduct 5-fold cross validation.Prediction performance is evaluated using Concordance index. Feature importance is computed by calculating C-index reduction in the test set with random permutations. For linear cox, an additional coefficient-derived hazard ratio feature importance is generated.

For the Bayesian analysis, we build a Bayesian Cox proportional hazards model using PyMC. We treat patients with no recurrence as being right-censored. We use normal priors for the predictor, and a log normal prior for the baseline hazard. Posterior estimates are summarized as hazard ratios with credible intervals, alongside uncertainty in the baseline hazard.

## Directory structure

This directory contains scripts from the 2 arms (supervised learning, Bayesian linear cox PH regression). The scripts for the supervised learning arm needs to be run in the order of: clinical_only_data.py --> rfs_hparam_search.py -->summarize_results.py --> model_feature_importance.py. The script for the Bayesian arm is: bbayesian_cox_ph.py

## Pseudocode (bayesian model)
- Prepare data by pulling out the predictors’ columns and standardising and centering the values.
- Partition the time range in question into intervals for the Cox model
- Fit the Bayesian Cox model and draw posterior samples
