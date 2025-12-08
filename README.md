# Robustness and Uncertainty Quantification in CNN based models

A comprehensive PyTorch framework for training and evaluating deep neural networks with various uncertainty quantification techniques, including **Temperature Scaling**, **Deep Ensemble**, and **MC Dropout**. The framework includes robust model training, evaluation pipelines, and the ability to test model robustness against diverse visual corruptions.

---

## Overview
The first section presents the results and analyzes them.
The second section after that explain the core code modules and functionality.  

Model robustness was measured by their performance metrics on a test set, that was augmented by a fixed set of different image corruptions, including blurring, noise and adversarial inputs.


This project provides modular components for:
- Training neural networks with multiple uncertainty quantification approaches
- Evaluating models on clean and corrupted data
- Applying diverse image corruptions for robustness evaluation
- Computing calibration metrics and uncertainty estimates

The three core modules are designed to work seamlessly together:

---

## Model Training, Evaluation and Robustness

### 1. Models and Training

Due to limited compute, I decided on using the CIFAR10 dataset using the ResNet18 CNN as a base model as a base.
I defined four model classes:
- Base ResNet18
- Temperature Calibrated ResNet18
- An MC Dropout version of ResNet18
- Deep Ensembles consisting of 5 ResNet18 models

Each of these four models were then trained on the CIFAR10 dataset using different data augmentation techniques.
In the baseline experiment the models were trained on the clean and un-augmented CIFAR10 dataset.
In the remaining three experiments, models were trained using the standard CIFAR10 data augmentations (RandomCrop, RandomHorizontalFlip) and Mixup training.
Additionally for each of the three experiments I defined a fixed ImageCorruptor object, defined in `engine.py` (see details in a later section).
These objects contain a fixed set of possible corruptions.
During training, to each input, independently with probability 0.3, a random corruption within the ImageCorruptor object is applied.
The three predefined ImageCorruptors are:
- 1: gaussian_noise, motion_blur, brightness, contrast
- 2: gaussian_blur, salt_and_pepper, jpeg compression
- 3: fog, frost, occlusion, elastic_transform

Each of the individual corruptions exist three times with different severity levels from light, medium to high.  

In each experiment, all four models were initialized with pretrained weights, and trained for 10 epochs.
The best model weights were determined by their validation loss on a validation set, to which the same ImageCorruptor object was applied as during training (deterministically, see more in the later sections) and saved.

### 2. Evaluation and Results

The trained models were evaluated on a test set, to which a fixed Evaluation ImageCorruption object was applied (deterministically).
An example of the Image Corruptions applied to an image:

**Evaluation Corruptions Example**
![Evaluation Corruptions Example](plots\corrutions_visualized.png)

Note that some corruptions are much harder distortions of the original image.
In particular, Frost, Fog and Brightness are the strongest image alterations, while Gaussian Noise and Elastic Transform are more subtle.  
This is by design, in order to evaluate the results on different corruptions "difficulties", as well as to compare the effectiveness of training using different corruption "difficulties".  
Also note that the effect of some corruptions differs strongly depending on the original image used.

Each combination of model type and training configuration was evaluated using the following metrics:
- Test Loss
- Accuracy
- ECE (Expected Calibration Error), computed over 15 bins.
- Confidence
- Energy
Additionally, for deterministic models (ResNet18, Calibrated ResNet18):
- Entropy
For stochastic models (MC Dropout, Deep Ensemble):
- Predictive Entropy
- Mutual Information

### Accuracy

The goal of these experiment was not to produce the model with the highest accuracy, but rather to compare the performance of different models under different training regimes.  
The first and simplest metric to start with is prediction accuracy, this also gives a sense of the difficulty of each Image Corruption
![Baseline Calibration Curves](plots\aggregated_accuracy.png)

We can see that the same set of corruptions consistently appear difficult across the different training regimes.
Training on strong Image Corruptions (Corruption list 3) aligns the prediction accuracy between different Image Corruptions, even those not seen in training, whereas weaker Image Corruptions (Corruption list 2) and training without Image Corruptions, Mixup and Dataaugmentation lead to a higher difference in prediction accuracies.

### Model Calibration Curves

The calibration curves plot per-bin confidences against the average accuracy of the predictions within the bin. Ideally the models prediction confidence aligns closely with its accuracy.  
The curve was computed using 15 bins, where bins containing fewer than 4 examples were omitted (these were always the lowest confidence bins), because their results are not statistically signifant and almost pure noise.
Points above the black reference line correspond to underconfident predictions, points below it correspond to overconfident predictions.
#### Comparing Calibration between Image Corruptions

**Baseline Model (Clean Data, No Corruption)**
![Baseline Calibration Curves](plots/resnet18_baseline_comparison.png)

All model classes are, when trained without any data augmentation, very uncalibrated.
In particular, the curves lie below the black reference line (which represents the calibration curve of a perfectly calibrated model), meaning that all models were systematically overconfident.
This is expected, as classification models tend to be overconfident, even on unseen in-disribution data, as is seen in the plot for Clean Data.  
The miscalibration is even higher on inputs that are shifted from the training distribution.  
Note that bins with extremely low confidence contain only a few examples, leading to a very noisy accuracy estimate, which is sometimes, per chance, higher than the the accuracy.

**Corruption 1 (Gaussian Noise, Motion Blur, Brightness, Contrast)**
![Corruption 1 Calibration Curves](plots/resnet18_corr1_aug_mixup_comparison.png)

Compared to the baseline, training with Mixup, Data Augmentation and additional image corruptions greatly improves model calibration.
Moreover, the calibration generalizes well to many corruptions types not seen during training, such as Elastic Transform, Occlusion, FGSM and jpg Compression.
The models appear to be slightly underconfident on clean data.

**Corruption 2 (Gaussian Blur, Salt & Pepper, JPEG)**
![Corruption 2 Calibration Curves](plots/resnet18_corr2_aug_mixup_comparison.png)

These models are also much better calibrated than the baseline, but notably worse than models trained on the first set of Image Corruptions.
This is even true for the calibration of some corruptions seen during training.  
The resut is interesting and slightly surprising.  
In my analysis it is likely due to the fact that Image Corruptions within this group are easier than the first (and the third) and therefore the model becomes slightly systematically overconfident on these corruptions.
Since the corruptions are "too easy" to learn, models trained on these corruptions tend to generalize worse to unseen corruption types compared to the first group.

**Corruption 3 (Fog, Frost, Occlusion, Elastic Transform)**
![Corruption 3 Calibration Curves](plots/resnet18_corr3_aug_mixup_comparison.png)

The third corruption group is the most difficult.
The models are neither systematically over- or underconfident, but are not as well calibrated as in the first group.  
Note that this group is the best calibrated model on the hardest image corruptions: Frost and Fog, but the first corruption group is better calibrated on the easy corruptions within this group: Elastic Transform, Occlusion.  
Training on excessively strong image corruptions appears to hurt calibration on weaker image corruptions.

#### Adversarial Corruptions

There are two adversarial corruptions, FGSM and PGD, which were not seen during training in any experiment, but are part of the evaluation corruptions.
FGSM significantly shifts the calibration curve of models trained on clean data, but not for the models trained with Image Corruptions, data augmentation and Mixup.

The same is not true for the multi-step attack PGD, which is able to significantly shift the calibration curve in all cases, albeit to a somewhat lesser extent for models trained on corrupted image data.

#### Comparing the model types

After this comparison between the performance of the models when trained on different Image Corruptions, we turn to a comparison between the calibration of the individual models.

**Baseline and Calibrated ResNet18**  
The calibration of these two models is very similar throughout each experiment. 
In general they seem capable of achieving good calibration when compared to the others and seem neither systematically over- or underconfident when trained with Image Corruptions.
The calibrated model uses temperature calibration and learns a temperature parameter T, which diffuses the predictions.
In practice T was always close to 1, resulting in similar predictions and entropies.
This suggests that at least in this experiment, temperature calibration is not very effective for achieving calibration, when compared to data augmentation, mixup and image corruptions or the utilization of stochastic models.

**Deep Ensemble**  
The Deep Ensemble is consistently the most well calibrated model and its calibration curve generalizes the best to unseen corruptions.
In particular the ensemble is the best calibrated model when trained on clean data and has the best calibration on the hardest corruptions: Frost, Fog and adversarial PGD examples.
However, the ensemble seems slightly systematically underconfident on clean data and easy Image Corruptions, such as Gaussian Noise.  
Due to the ensemble relying on multiple models with different weights, the ensemble produces the best calibration overall and predictions that tend to be more conservative than other models.  

**MC Dropout**  
This model type generally has the worst calibration, the predictions were calculated over seperate 10 forward passes for each example.
The model seems biased towards overconfidence, with its calibration curve often being the most overconfident amongs the models.  
This is opposite to the Deep Ensemble approach, which is likely due to the fact that the ResNet18 model only has a single dropout layer, and therefore much less model richness than the Ensemble. 
It is likely that a deeper model with more dropout layers would produce results more similar to the ensemble.  
This is further evidenced in a comparison of the predictive entropy of the two models.

### Entropy


**(Predictive) Entropy Comparison**
![(Predictive) Entropy Comparison](plots\aggregated_uncertainty.png)

In line with the previous discussion, MC Dropout predictions have significantly lower predictive entropy than Deep Ensembles. 
Most drastically this is the case when the models are trained on clean data only.
This is probably a result of the shallow depth of ResNet18 and only its single Dropout layer.  
The entropies of the base ResNet18 model and its calibrated version are very closely aligned, showing that temperature calibration alone was insufficient for significantly altering the prediction entropy. 

Next we consider mutual information, which can be used as a measure of the the disagreement between individual predictions in a stochastic model.
It can be used as a measure for epistemic/model uncertainty.

**Mutual Information - Deep Ensemble**
![Mutual Information - Deep Ensemble](plots\ensemble_mutual_information_barplot.png)

Deep Ensemble predictions disagree most on the hardest data corruptions, which is unsurprising, as we would also expect these to have the highest model uncertainty.  
Note that the mutual information for all corruption types is the lowest in the baseline training regime, this is due to the fact that the clean training data distribution is the most narrow, so that separate submodels nevertheless learn similar features, leading to low mutual information.
On the other hand, data augmentation widens the data distribution and allows different models to focus on different features, resulting in higher mutual information.  
MC Dropout produced mutual information that was excessively low, meaning that seperate predictions nevertheless have an overly high degree of conformity, underlining that the ResNet18 architecture does not lend itself well to MC Dropout.

### Conclusion

These experiments show that the choice of training regime and model type has a strong impact on robustness and prediction reliability. Training only on clean data leads to overconfident models that fail under distribution shift. In contrast, combining data augmentation, Mixup, and image corruptions greatly improves calibration, confidence alignment, and prediction stability, and generalizes well to corruptions not seen during training. Training on moderately strong corruptions provides the best overall generalization, while very easy or extremely strong corruptions trade off performance on other distortion types.

Adversarial evaluation reveals an important limitation: although FGSM attacks are handled more gracefully after corruption-based training, all models remain vulnerable to PGD, showing that natural corruption robustness does not generalize to adversarial robustness.

Among the model types, Deep Ensembles consistently perform best: they are the most robust, best calibrated, and most conservative in their confidence—especially under severe corruptions and adversarial conditions. MC Dropout, in contrast, showed limited benefits in this architecture.



## Core Modules

### 1. **models.py** - Model Architecture & Uncertainty Wrappers

Provides functions for loading pretrained models and wrapper classes that implement different uncertainty quantification techniques.

#### Key Functions & Classes:

**`get_pretrained_model()`**
- Loads pretrained architectures: **ResNet18**, **DenseNet121**, or **ViT-Small**
- Adjusts final layer for specified number of classes

**`get_trained_model()`**
- Flexible model loading with support for:
  - Different architectures
  - Training configurations (data augmentation, mixup)
  - Corruption-specific training
  - Calibrated vs uncalibrated weights
  - Ensemble and MC Dropout models via `model_string` parameter

**`TemperatureScaledModel`** - Temperature Scaling for Calibration
- Wraps any model and applies post-hoc temperature scaling
- Uses **LBFGS optimization** to fit a single temperature parameter on validation data
- Improves prediction calibration without retraining

**`MCDropoutModel`** - Monte Carlo Dropout
- Enables MC Dropout during inference for uncertainty estimation
- Performs multiple stochastic forward passes (default: 5 samples)
- Computes:
  - **Predictive Entropy**: Uncertainty of the averaged predictions across samples
  - **Mutual Information**: Disagreement between individual MC samples (epistemic uncertainty)
- Supports both deterministic and stochastic inference modes

**`DeepEnsemble`** - Ensemble-based Uncertainty
- Manages multiple independently trained sub-models
- Each model initialized with parameter noise to break symmetry
- Computes same uncertainty metrics as MC Dropout:
  - **Predictive Entropy**: From consensus prediction
  - **Mutual Information**: From disagreement across ensemble members
- Compatible with `train_pipeline` for distributed training

#### Design Principles:
- All models implement `get_savepath()` for consistent weight management
- All stochastic models implement `get_entropies()` for uniform uncertainty computation
- Fully compatible with the training and evaluation pipelines

---

### 2. **engine.py** - Training & Image Corruption

Contains the `train_pipeline` function and the `ImageCorruptor` class for comprehensive model training and robustness evaluation.

#### `train_pipeline()` - Universal Training Interface

A flexible training loop compatible with **all model types** (standard models, Ensemble, MC Dropout).

**Features:**
- Automatic best model selection based on validation metrics
- Supports **data augmentation** and **mixup** strategies
- Optional **image corruption** during training
- Handles both deterministic and stochastic models
- Per-model optimizer management (especially for ensembles)
- Learning rate scheduling with support for ReduceLROnPlateau
- Detailed training history tracking

**Key Parameters:**
- `model`: Any PyTorch model (standard, ensemble, or MC Dropout)
- `optimizer`: Can be `None` for ensemble models (the ensemble object contains its own per-sub-model optimizers)
- `use_mixup`: Enable mixup data augmentation (mixing images and labels)
- `corruptor`: Optional ImageCorruptor for robustness training
- `corruption_num`: Specify which predefined corruption object to train with (None,1,2,3)
- `stochastic`: Set `True` for ensemble/MC Dropout, `False` for deterministic models

**Compatibility:**
- Works with models from `models.py` without modification
- Automatically detects model type and applies appropriate training strategy
- Saves best weights according to model's `get_savepath()` method

---

#### `ImageCorruptor` - Multi-mode Corruption Pipeline

A sophisticated image corruption class with **dual operating modes** for flexible robustness evaluation.

**Supported Corruptions:**
- **Noise-based**: Gaussian noise, salt-and-pepper noise
- **Blur-based**: Gaussian blur, motion blur
- **Spatial**: Elastic transforms, occlusion
- **Weather**: Fog, frost, snow (brightness/contrast variations)
- **Compression**: JPEG compression artifacts
- **Adversarial**: FGSM and PGD attacks

**Training Mode** (`mode='train'`)
- Per-example probabilistic corruption
- Each sample corrupted with probability `p_corr` (default: 0.3)
- Randomly selects one corruption type per corrupted sample
- Useful for robustness training via data augmentation
- Returns: `(B, C, H, W)` - same shape as input

**Evaluation Mode** (`mode='eval'`)
- Applies **every corruption** to each input once
- Deterministic, no randomization
- Designed for comprehensive robustness testing
- Returns: `(B, N_corr, C, H, W)` where `N_corr` is number of corruption types
- Enables systematic evaluation across all corruption variations

**Customization:**
- Each corruption supports parameters (e.g., `sigma` for Gaussian noise, `amount` for salt-and-pepper)
- Compatible with any dataset via `normalize_fn` and `denormalize_fn` callbacks
- Optional model reference for adversarial attacks (FGSM/PGD)

---

### 3. **evaluation.py** - Model Evaluation & Metrics

Comprehensive evaluation framework with the `evaluation_pipeline` function and visualization utilities.

#### `evaluation_pipeline()` - Universal Evaluation Interface

A flexible evaluation loop compatible with **all model types** from `models.py`.

**Computed Metrics:**
- **Classification**: Accuracy
- **Confidence**: Max softmax probability
- **Loss**: Cross-entropy loss
- **Calibration**: Expected Calibration Error (ECE)
- **Uncertainty (Deterministic)**: Shannon entropy from softmax distribution
- **Uncertainty (Stochastic)**:
  - **Predictive Entropy**: Entropy of averaged predictions (aleatoric uncertainty)
  - **Mutual Information**: Disagreement across samples (epistemic uncertainty)
- **Energy Score**: Logsumexp of logits

**Key Parameters:**
- `model`: Any model from `models.py` (automatically detects if stochastic)
- `data_loader`: Test dataset
- `corruptor`: Optional ImageCorruptor to evaluate on corrupted data
- `calibration_curve`: Set to True to compute reliability diagrams (confidence vs accuracy)
- `stochastic`: Auto-detected; toggles uncertainty metric computation

**Dual Evaluation:**
- **Clean Split**: Evaluates on unperturbed images
- **Corruption Split**: Applies ImageCorruptor in eval mode
  - Tests all corruption types automatically
  - Aggregates metrics across corruption variations
  - Provides per-corruption breakdown in results

**Output Format:**
- Nested dictionary structure:
  ```python
  results = {
      "normal": {                 # Clean data metrics
          "accuracy": float,
          "loss": float,
          "confidence": float,
          "entropy" or "predictive_entropy": float,
          "mutual_information": float (if stochastic),
          "ece": float,
          "energy": float,
          "calibration": {...}    # Optional reliability diagram data
      },
      "corruption": {
          "gaussian_noise_0": {
              "params": {...},
              "metrics": {...}    # Same as above
          },
          ...
      }
  }
  ```

**Compatibility:**
- Works seamlessly with deterministic models (entropy only)
- Works seamlessly with stochastic models (predictive_entropy + mutual_information)
- Automatically selects appropriate metrics based on model type
- Handles ensemble and MC Dropout's `get_entropies()` interface

---

## Workflow Example

```python
from models import get_trained_model, MCDropoutModel, DeepEnsemble
from engine import train_pipeline, get_dataloaders, ImageCorruptor
from evaluation import evaluation_pipeline, save_multiple_results_to_csv

# 1. Setup data and corruptions
train_loader, val_loader, test_loader, mean, std, norm_fn, denorm_fn = get_dataloaders(
    'CIFAR10', batch_size=128, augment=True
)

# 2. Create corruption pipeline
corruptor = ImageCorruptor(
    corruption_list=[
        ('gaussian_noise', {'sigma': 0.05}),
        ('motion_blur', {'size': 5}),
        ('brightness', {'factor': 0.5}),
    ],
    p_corr=0.3
)

# 3. Train models with train_pipeline (works with any model type)
baseline_model = get_trained_model('resnet18', calibrated=False)
history = train_pipeline(
    model=baseline_model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=torch.nn.CrossEntropyLoss(),
    optimizer=torch.optim.Adam(baseline_model.parameters()),
    aug=True,
    use_mixup=True,
    corruptor=corruptor,
    num_epochs=20
)

# 4. Evaluate with evaluation_pipeline
results = evaluation_pipeline(
    model=baseline_model,
    data_loader=test_loader,
    criterion=torch.nn.CrossEntropyLoss(),
    num_classes=10,
    corruptor=corruptor,
    stochastic=False,
    calibration_curve=True
)

# 5. Compare multiple approaches
results_list = [
    evaluation_pipeline(baseline, test_loader, ...),
    evaluation_pipeline(ensemble, test_loader, ...),
    evaluation_pipeline(mc_dropout, test_loader, ...),
]
save_multiple_results_to_csv(results_list, model_names, 'comparison')
```

---

## Key Design Features

### Modular Compatibility
- **models.py** provides multiple model types with unified interface
- **engine.py** training loop automatically adapts to any model type
- **evaluation.py** metrics automatically detect and handle model differences

### Flexibility
- Mix-and-match training strategies: augmentation, mixup, corruption, temperature scaling
- Corruption pipeline supports both augmentation (training) and evaluation modes
- Metrics computation tailored to model type (entropy vs predictive_entropy)

### Robustness Testing
- Comprehensive corruption support (noise, blur, weather, adversarial)
- Dual-mode ImageCorruptor for both training and evaluation
- Per-corruption metric breakdown for detailed analysis
