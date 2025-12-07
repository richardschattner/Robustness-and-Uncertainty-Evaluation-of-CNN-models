import torch
import torch.nn as nn
from torch.optim import AdamW
import torch.nn.functional as F
from pathlib import Path

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------- Methods to load a "normal" model without uncertainty techniques -----------------------

# Load a pretrained model
# -----------------------
def get_pretrained_model(model_name='resnet18', num_classes=10, pretrained=True):
    """
    Returns a pretrained model: ResNet18, DenseNet121, or ViT-Small (from timm)
    with final layer adjusted for num_classes
    """
    model_name = model_name.lower()
    if model_name == 'resnet18':
        from torchvision.models import resnet18
        model = resnet18(pretrained=pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'densenet121':
        from torchvision.models import densenet121
        model = densenet121(pretrained=pretrained)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif model_name == 'vit-small':
        import timm
        model = timm.create_model('vit_small_patch16_224', pretrained=pretrained, num_classes=num_classes)
    else:
        raise ValueError("model_name must be 'resnet18', 'densenet121' or 'vit-small'")
    return model.to(device)

def get_trained_model(model_name='resnet18', aug=False, mixup=False, corr_num=None, calibrated=False, dataset="CIFAR10", num_classes=10, model_string=None):
    """
    Load a trained model with weights according to specified configuration.
    
    Args:
        model_name: str, name of the model architecture ('resnet18', 'densenet121', 'vit-small')
        aug: bool, whether the model was trained with data augmentation
        mixup: bool, whether the model was trained with mixup
        corr_num: int or None, corruption number if the model was trained on corrupted data
        calibrated: bool, whether to load calibrated model weights
        dataset: str, dataset name (used for weights file path)
        num_classes: int, number of output classes for the model
        model_string: str or None, optional model identifier string matching get_savepath naming convention.
                      If provided, overrides other parameters and loads from the path determined by model_string.
                      Format examples:
                        - "resnet18_baseline" (clean data, no aug/mixup)
                        - "resnet18_clean_aug" (clean data with augmentation)
                        - "resnet18_clean_aug_mixup" (clean data with aug and mixup)
                        - "resnet18_corr1" (corruption 1, no aug/mixup)
                        - "resnet18_corr2_aug_mixup" (corruption 2 with aug and mixup)
                        - "ensemble5_baseline" (5-model ensemble)
                        - "ensemble5_corr3_aug" (ensemble on corruption 3 with augmentation)
                        - "mcdropout_baseline" (MC Dropout model)
                        - "mcdropout_corr1_aug_mixup" (MC Dropout with corruption 1 and both aug/mixup)
                      Calibrated models: append "_calibrated" before ".pth"
    
    Returns:
        a trained model loaded with weights according to the specified configuration.
        the weights file path.
    
    Assumes weights are stored in './models/{dataset}/{model_dir}/' directory.
    
    Special handling:
        - Ensemble models: Creates a DeepEnsemble with 5 sub-models and loads the pre-trained weights
        - MC Dropout models: Creates an MCDropoutModel wrapper and loads the weights
        - Standard models: Loads directly into the model
    """
    import re
    
    model = None
    model_type = None
    
    # If model_string is provided, parse it to extract configuration
    if model_string is not None:
        # Determine model type and directory from model_string
        if model_string.startswith("ensemble"):
            # Extract ensemble size: ensemble5, ensemble10, etc.
            ensemble_match = re.match(r'ensemble(\d+)', model_string)
            if ensemble_match:
                num_models = int(ensemble_match.group(1))
                model_type = "ensemble"
                base_model_dir = "ensemble"
            else:
                raise ValueError(f"Invalid model_string format for ensemble: {model_string}")
        elif model_string.startswith("mcdropout"):
            model_type = "mcdropout"
            base_model_dir = "mcdropout"
        else:
            # Standard model (resnet18, densenet121, vit-small)
            # Extract base architecture from model_string
            for arch in ["resnet18", "densenet121", "vit-small"]:
                if model_string.startswith(arch):
                    model_type = "standard"
                    model_name = arch
                    break
            else:
                raise ValueError(f"Unknown model architecture in model_string: {model_string}")
            
            # Check if calibrated
            if model_string.endswith("_calibrated"):
                base_model_dir = f"{model_name}_calibrated"
                model_string_for_path = model_string[:-len("_calibrated")]
                calibrated = True
            else:
                base_model_dir = model_name
                model_string_for_path = model_string
        
        # Load from the directory corresponding to model type
        save_directory = f'./models/{dataset}/{base_model_dir}/'
        
        # Construct full path with .pth extension
        if model_type == "standard":
            weights_path = save_directory + model_string_for_path + '.pth'
        else:
            weights_path = save_directory + model_string + '.pth'
        
        # Create model structure based on type
        if model_type == "ensemble":
            # Create ensemble structure without parameter noise (will be loaded from checkpoint)
            ensemble_temp = DeepEnsemble(
                model_name='resnet18',
                num_models=num_models,
                num_classes=num_classes,
                pretrained=True,
                param_noise_std=0.0,  # No noise since we're loading pre-trained weights
                device=device
            )
            model = ensemble_temp
        elif model_type == "mcdropout":
            # Create base model first, then wrap in MCDropoutModel
            base_model = get_pretrained_model(model_name='resnet18', num_classes=num_classes, pretrained=True)
            model = MCDropoutModel(base_model, device=device)
        else:  # model_type == "standard"
            model = get_pretrained_model(model_name=model_name, num_classes=num_classes, pretrained=True)
    
    else:
        # Original parameter-based loading
        model_type = "standard"
        model = get_pretrained_model(model_name=model_name, num_classes=num_classes, pretrained=True)

        # Get correct directory for weights based on calibrated flag
        base_model_dir = f'{model_name}_calibrated' if calibrated else model_name
        save_directory = f'./models/{dataset}/{base_model_dir}/'

        # Get model filename according to naming convention
        filename = model_name
        if corr_num:
            filename += f'_corr{corr_num}'
            if aug and mixup:
                filename += '_aug_mixup'
            elif aug or mixup:
                raise ValueError("Models are only trained on corruption with no augmentation and no mixup, or both")
        # Get names for clean-trained models
        else:
            if not aug and not mixup:
                filename += '_baseline'
            elif aug and mixup:
                filename += '_clean_aug_mixup'
            elif aug:
                filename += '_clean_aug'
            else:
                raise ValueError("Models are only trained on clean data with no augmentation, with augmentation and mixup, or with augmentation only")
        
        # Add calibrated suffix if needed
        if calibrated:
            filename += '_calibrated'
        
        weights_path = save_directory + filename + '.pth'
    
    # Load weights - handle both dict format (calibrated) and direct state_dict (uncalibrated)
    loaded = torch.load(weights_path, map_location=device)
    if isinstance(loaded, dict) and 'model_state_dict' in loaded:
        # Calibrated model saved as dict with model_state_dict and temperature
        model.load_state_dict(loaded['model_state_dict'])
    else:
        # Uncalibrated model saved as direct state_dict (for standard, ensemble, and mcdropout)
        model.load_state_dict(loaded)
    
    return model, weights_path


# --------------------------- Temperature Scaling for Uncertainty Calibration ---------------------------

class TemperatureScaledModel(torch.nn.Module):
    """Wrapper that applies temperature scaling to logits for uncertainty calibration."""
    def __init__(self, model, device='cpu'):
        super().__init__()
        self.model = model
        self.temperature = torch.nn.Parameter(torch.ones(1).to(device))
        self.device = device

    def forward(self, x):
        logits = self.model(x)
        return logits / self.temperature

    def set_temperature(self, valid_loader, corruptor=None, use_mixup=False, mixup_alpha=1.0):
        """
        Fit temperature by minimizing Cross entropy on valid_loader (using LBFGS).
        
        Args:
            valid_loader: DataLoader for validation set
            corruptor: Optional ImageCorruptor object from engine.py to apply corruptions
            use_mixup: Whether to apply mixup during training (uses corrupted images if corruptor is present)
            mixup_alpha: Alpha parameter for mixup Beta distribution
        
        Returns:
            temperature: The fitted temperature value
        """
        from engine import mixup_data, mixup_criterion
        
        self.to(self.device)
        self.model.to(self.device)
        self.model.eval()
        
        if corruptor is not None:
            corruptor.train()  # Set corruptor to training mode
            corruptor.model = self.model

        # gather logits and labels
        logits_list = []
        y_a_list = []
        y_b_list = []
        lam_list = []
        
        with torch.no_grad():
            for imgs, labels in valid_loader:
                imgs = imgs.to(self.device)
                labels = labels.to(self.device)
                
                # Apply corruptor if provided
                if corruptor is not None:
                    imgs = corruptor(imgs, y=labels)
                
                # Apply mixup if enabled
                if use_mixup:
                    imgs, y_a, y_b, lam = mixup_data(imgs, labels, mixup_alpha)
                    y_a_list.append(y_a)
                    y_b_list.append(y_b)
                    lam_list.append(torch.full((y_a.shape[0],), lam, device=self.device))
                
                # Forward pass
                logits = self.model(imgs)
                logits_list.append(logits)
        
        # Concatenate all logits (keep on device)
        logits = torch.cat(logits_list, dim=0)
        
        # Prepare labels for loss computation
        if use_mixup:
            y_a_all = torch.cat(y_a_list, dim=0)
            y_b_all = torch.cat(y_b_list, dim=0)
            lam_all = torch.cat(lam_list, dim=0)
            labels_all = None  # Not used in mixup case
        else:
            # Labels were not collected in the loop above, so we need to iterate again
            # This is inefficient but maintains correctness
            labels_list = []
            with torch.no_grad():
                for imgs, labels in valid_loader:
                    labels_list.append(labels.to(self.device))
            labels_all = torch.cat(labels_list, dim=0)
            y_a_all, y_b_all, lam_all = None, None, None

        # Optimize temperature using LBFGS
        self.temperature.data = torch.ones_like(self.temperature.data)
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=50)

        CE = torch.nn.CrossEntropyLoss(reduction='none')  # Use 'none' for per-sample loss

        def eval_closure():
            optimizer.zero_grad()
            scaled_logits = logits / self.temperature
            
            if use_mixup:
                # Mixup criterion: weighted combination of per-sample losses
                loss_a = CE(scaled_logits, y_a_all)
                loss_b = CE(scaled_logits, y_b_all)
                loss = (lam_all * loss_a + (1 - lam_all) * loss_b).mean()
            else:
                # Standard cross-entropy (mean over samples)
                loss = CE(scaled_logits, labels_all).mean()
            
            loss.backward()
            return loss

        optimizer.step(eval_closure)
        return self.temperature.item()


# --------------------------- MC Dropout ---------------------------
# Training is the same as the normal model; only inference changes
# Only needs compatibility with evaluation_pipeline

class MCDropoutModel(torch.nn.Module):
    """Wrapper that enables MC Dropout during inference for uncertainty estimation."""
    def __init__(self, model, device='cpu'):
        super().__init__()
        self.model = model
        self.device = device
        self.is_mc_dropout = True
        self._dropout_enabled = False

    def forward(self, x):
        """Returns logits; if _dropout_enabled is True, performs MC Dropout.
            If _dropout_enabled is False, behaves like a normal model.
            If _dropout_enabled is True, returns logits of shape (B, M, K) where M is number of samples.
        """
        if self._dropout_enabled:
            logits_list = []
            for _ in range(5):  # Default to 5 MC samples
                logits = self.model(x)
                logits_list.append(logits)

            return torch.stack(logits_list, dim=1)  # (B, M, K)
        else:
            return self.model(x)

    def to(self, device):
        self.device = device
        self.model.to(device)
        return super().to(device)

    def enable_dropout(self):
        """Put Dropout modules in train() while disabling all others (like BatchNorm)
        """
        # ensure all layers are in eval mode
        self._dropout_enabled = True
        self.model.eval()
        for m in self.model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.train()
    
    def disable_dropout(self):
        """Disable MC Dropout by putting model in eval mode."""
        self._dropout_enabled = False
        self.model.eval()


    @torch.no_grad()
    def get_entropies(self, x): 
        """Return predictive entropies and mutual information for input x.
        logits: tensor of shape (B, M, K) from get_logits"""
        self.enable_dropout()
        logits = self(x) # (B, M, K)
        self.disable_dropout()

        probs = F.softmax(logits, dim=-1)                  # (B, M, K)
        mean_probs = probs.mean(dim=1)                     # (B, K)

        # predictive entropy, mutual information; predictive entropy - expected entropy
        predictive_entropy = -(mean_probs * mean_probs.clamp_min(1e-12).log()).sum(dim=-1)  # (B,)
        mutual_information = predictive_entropy - (-(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=-1).mean(dim=1))  # (B,)
        
        return predictive_entropy, mutual_information


    # TODO rewrite this method for MC DropoutModel
    def get_savepath(self, dataset = "CIFAR10", data = "weights", aug=False, mixup=False, corruption_number=None):
        """
        Generate a save path for the MC Dropout model weights or validation csv.
        Naming convention is as follows:
            Each file name is "mcdropout_corr{corruption_number if not None}_{aug if aug}_{mixup if mixup}_.pth" or ".csv"
        Args:
            dataset: str, dataset name
            data: str, one of "weights", "train", or "val"
            aug: bool, whether the model was trained with data augmentation
            mixup: bool, whether the model was trained with mixup
            corruption_number: int or None, corruption number if the model was trained on corrupted data
        """
    
        if data not in ["weights", "train", "val"]:
            raise ValueError("data must be 'weights', 'train', or 'val'")
        
        if data == "weights":
            base_path = f"./models/{dataset}/mcdropout/"
            Path(base_path).mkdir(parents=True, exist_ok=True)
            extension = ".pth"
        elif data == "train":
            base_path = f"./training_stats/{dataset}/mcdropout/"
            Path(base_path).mkdir(parents=True, exist_ok=True)
            extension = ".csv"
        else:  # data == "val"
            base_path = f"./validation_results/{dataset}/mcdropout/"
            Path(base_path).mkdir(parents=True, exist_ok=True)
            extension = ".csv"

        model_name = "mcdropout"
        
        if corruption_number is not None:
            model_name += f"_corr{corruption_number}"
        
        if aug:
            model_name += "_aug"
        
        if mixup:
            model_name += "_mixup"
        
        full_path = base_path + model_name + extension
        return full_path

            

# ----------------------------- Deep Ensemble -----------------------------

class DeepEnsemble(nn.Module):
    """
    Minimal Deep Ensemble class:
      - models: list of independently initialized models
      - each model gets additive Gaussian noise on parameters to break symmetry
      - supports training and uncertainty estimation
    """
    def __init__(self,
                 model_name="resnet18",
                 num_models=5,
                 num_classes=10,
                 pretrained=True,
                 param_noise_std=0.05,
                 device="cuda"):
        super().__init__()

        self.device = device
        self.is_ensemble = True
        self.models = nn.ModuleList()

        for i in range(num_models):
            m, path = get_trained_model(model_name, num_classes=num_classes, calibrated=False)
            m = m.to(device)
            self._add_parameter_noise(m, std=param_noise_std)
            self.models.append(m)

        # One optimizer per model for independence between models
        self.optimizers = [
            AdamW(model.parameters(), lr=1e-3)
            for model in self.models
        ]

    @staticmethod
    def _add_parameter_noise(model, std=0.01):
        """Add small Gaussian noise to every parameter to break weight symmetry"""
        with torch.no_grad():
            for p in model.parameters():
                noise = torch.randn_like(p) * std
                p.add_(noise)

    def forward(self, x):
        """
        Forward returns ensemble mean logits.
        """
        logits_list = []
        for m in self.models:
            logits_list.append(m(x))
        logits = torch.stack(logits_list, dim=0)  # (M, B, K)
        return logits.mean(dim=0)                # (B, K)

    def predict(self, x):
        """Return ensemble mean *probabilities*."""
        with torch.no_grad():
            logits = self.forward(x)
            return F.softmax(logits, dim=-1)

    def get_entropies(self,x):
        """Return predictive entropies and mutual information for input x."""
        with torch.no_grad():
            logits_list = []
            for m in self.models:
                logits_list.append(m(x))
            logits = torch.stack(logits_list, dim=0)  # (M, B, K)
            probs = F.softmax(logits, dim=-1)         # (M, B, K)
            mean_probs = probs.mean(dim=0)            # (B, K)
            # predictive entropy
            entropy = -(mean_probs * mean_probs.clamp_min(1e-12).log()).sum(dim=-1)  # (B,)
            # mutual information; predictive entropy - expected entropy
            mutual_information = entropy - (-(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=-1).mean(dim=0))  # (B,)
            return entropy, mutual_information
        
    def get_savepath(self, dataset = "CIFAR10", data = "weights", aug=False, mixup=False, corruption_number=None):
        """
        Generate a save path for the ensemble model weights or validation csv.
        Naming convention is as follows:
            Each file name is "ensemble{n_models}_corr{corruption_number if not None}_{aug if aug}_{mixup if mixup}_.pth" or ".csv"
        Args:
            base_path: str, base directory to save the model
            aug: bool, whether the model was trained with data augmentation
            mixup: bool, whether the model was trained with mixup
            corruption_number: int or None, corruption number if the model was trained on corrupted data
        """
    
        if data not in ["weights", "train", "val"]:
            raise ValueError("data must be 'weights' or 'train' or 'val'")
        
        if data == "weights":
            base_path = f"./models/{dataset}/ensemble/"
            Path(base_path).mkdir(parents=True, exist_ok=True)
            extension = ".pth"
        elif data == "train":
            base_path = f"./training_stats/{dataset}/ensemble/"
            Path(base_path).mkdir(parents=True, exist_ok=True)
            extension = ".csv"
        else:  # data == "val"
            base_path = f"./validation_results/{dataset}/ensemble/"
            Path(base_path).mkdir(parents=True, exist_ok=True)
            extension = ".csv"

        model_name = f"ensemble{len(self.models)}"
        
        if corruption_number is not None:
            model_name += f"_corr{corruption_number}"
        
        if aug:
            model_name += "_aug"
        
        if mixup:
            model_name += "_mixup"
        
        full_path = base_path + model_name + extension
        return full_path

    def train(self):
        for model in self.models:
            model.train()
    def eval(self):
        for model in self.models:
            model.eval()

    def train_pipeline(
                self,
                train_loader,
                val_loader,
                criterion,
                scheduler=None,
                num_epochs=10,
                aug = False,
                use_mixup=False,
                mixup_alpha=1.0,
                corruption_num = None,
                mean=None,
                std=None,
                normalize_fn=None,
                denormalize_fn=None):
        
        from engine import train_pipeline

        return train_pipeline(
                        model = self,
                        train_loader = train_loader, 
                        val_loader = val_loader, 
                        criterion = criterion, 
                        aug = aug,
                        optimizer = None,
                        save_model_path = None, 
                        num_epochs = num_epochs, 
                        use_mixup = use_mixup, 
                        mixup_alpha = mixup_alpha, 
                        corruption_num = corruption_num,
                        mean = mean, 
                        std = std, 
                        normalize_fn = normalize_fn, 
                        denormalize_fn = denormalize_fn, 
                        device = self.device,
                        stochastic = True)
    
    def evaluation_pipeline(
        self,
        data_loader,
        criterion,
        ):
        from evaluation import evaluation_pipeline
        from engine import get_eval_corruptor, get_dataloaders
        
        train_loader, val_loader, test_loader, mean, std, normalize_fn, denormalize_fn = get_dataloaders(
            'CIFAR10',
            batch_size=128,
            augment=False
        )

        corruptor = get_eval_corruptor(
            model=self,
            mean=mean,
            std=std,
            normalize_fn=normalize_fn,
            denormalize_fn=denormalize_fn
        )
        return evaluation_pipeline(
            model=self,
            data_loader=test_loader,
            criterion=criterion,
            num_classes=10,
            corruptor=corruptor,
            device=self.device,
            calibration_curve=True,
            stochastic=True)
        

def train_ensemble(aug=False, use_mixup=False, corr_num=None, num_epochs=10, num_models=5):
    """
    Train a DeepEnsemble model on CIFAR10.
    
    Args:
        aug: bool, whether to use data augmentation
        use_mixup: bool, whether to use mixup during training
        corr_num: int or None, corruption number to train with (1, 2, 3, or None for clean)
        num_epochs: int, number of training epochs
        num_models: int, number of models in the ensemble
    
    Returns:
        ensemble: trained DeepEnsemble model
        history: training history dict
    """
    from engine import get_dataloaders, get_corruptor
    
    # Create ensemble
    ensemble = DeepEnsemble(
        model_name='resnet18',
        num_models=num_models,
        num_classes=10,
        pretrained=True,
        param_noise_std=0.05,
        device=device
    )
    
    # Get dataloaders
    train_loader, val_loader, test_loader, mean, std, norm_fn, denorm_fn = get_dataloaders(
        'CIFAR10',
        batch_size=128,
        augment=aug
    )
    
    # Create corruptor if specified
    corruptor = None
    if corr_num is not None:
        corruptor = get_corruptor(
            number=corr_num,
            p_corr=0.3,
            mean=mean,
            std=std,
            normalize_fn=norm_fn,
            denormalize_fn=denorm_fn
        )
        corruptor.train()
    
    # Create criterion
    criterion = torch.nn.CrossEntropyLoss()
    
    # Train using the ensemble's built-in train method
    history = ensemble.train_pipeline(
                train_loader,
                val_loader,
                criterion,
                scheduler=None,
                num_epochs=10,
                aug = aug,
                use_mixup=use_mixup,
                mixup_alpha=1.0,
                corruption_num = corr_num,
                mean=mean,
                std=std,
                normalize_fn=norm_fn,
                denormalize_fn=denorm_fn)
    
    return ensemble, history

# Example usage: train an ensemble on clean data with augmentation and mixup
#ensemble_model, training_history = train_ensemble(
#    aug=False,
#    use_mixup=False,
#    corr_num=None,
#    num_epochs=10,
#    num_models=5
#)

