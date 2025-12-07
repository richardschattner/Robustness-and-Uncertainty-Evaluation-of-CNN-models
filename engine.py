import copy
import numpy as np
import random
import io
from tqdm import tqdm
from PIL import Image
try:
    from scipy import ndimage as ndi
except Exception:
    ndi = None

import torch
from torch.utils.data import DataLoader, random_split
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import torchattacks


""""
Contains: 
    get_dataloaders: to load CIFAR-10 and STL-10 datasets
    train_pipeline: training loop with optional mixup and corruption augmentation
    ImageCorruptor: class to apply various image corruptions in train/eval mode
        train: randomly applies corruptions per-example with probability p_corr
        eval: applies all corruptions to each example and stacks results -> (B, N_corr, C, H, W) tensor output
"""

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Fix Seed
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
random.seed(SEED)
np.random.seed(SEED)

# Dataloader function for CIFAR-10 / STL-10
def get_dataloaders(dataset_name='CIFAR10',
                    batch_size=128,
                    augment=False,
                    val_split=0.1,
                    img_size=None):
    """
    Returns:
        train_loader, val_loader, test_loader, mean, std, normalize_fn, denormalize_fn

    normalize_fn(tensor) and denormalize_fn(tensor) accept a torch tensor of shape (B,C,H,W)
    and return a tensor of same shape on the same device.
    """
    name = dataset_name.upper()
    if name == "CIFAR10":
        Dataset = torchvision.datasets.CIFAR10
        mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
        default_size = 32
        train_raw = Dataset(root="./data", train=True, download=True)
        test_raw  = Dataset(root="./data", train=False, download=True)
    elif name == "STL10":
        Dataset = torchvision.datasets.STL10
        mean, std = (0.4467, 0.4398, 0.4066), (0.2241, 0.2215, 0.2239)
        default_size = 96
        train_raw = Dataset(root="./data", split="train", download=True)
        test_raw  = Dataset(root="./data", split="test", download=True)
    else:
        raise ValueError("dataset_name must be 'CIFAR10' or 'STL10'")

    if img_size is None:
        img_size = default_size

    # transforms for dataset objects
    train_transforms = [transforms.Resize(img_size)]
    if augment:
        train_transforms += [transforms.RandomCrop(img_size, padding=4),
                             transforms.RandomHorizontalFlip()]
    train_transforms += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    train_raw.transform = transforms.Compose(train_transforms)

    test_raw.transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    # train/val split
    n = len(train_raw)
    val_n = int(n * val_split)
    train_n = n - val_n
    generator = torch.Generator().manual_seed(SEED)
    train_subset, val_subset = random_split(train_raw, [train_n, val_n], generator=generator)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_raw, batch_size=batch_size, shuffle=False, num_workers=0)

    # normalization helper functions (use device of input tensor)
    def normalize_fn(x):
        # x: (B,C,H,W) in [0,1] float (or any range) — this assumes x is in pixel [0,1]
        # but typical dataset pipeline already returns normalized tensors; this helper is useful for manual conversions.
        mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
        std_t  = torch.tensor(std, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
        return (x - mean_t) / std_t

    def denormalize_fn(x):
        # x: (B,C,H,W) normalized -> returns pixel-space [0,1]
        mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
        std_t  = torch.tensor(std, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
        return (x * std_t) + mean_t

    return train_loader, val_loader, test_loader, mean, std, normalize_fn, denormalize_fn


# -----------------------
# Mixup utility function, mixes two training examples and their labels
def mixup_data(x, y, alpha=1.0):
    """computes the mixup input. Samples lambda from Beta(alpha, alpha)"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """criterion/loss function for the combined input"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# -----------------------
# 5. Training pipeline
def train_pipeline(model,
                   train_loader,
                   val_loader,
                   criterion,
                   optimizer,
                   aug,
                   save_model_path = None,
                   stochastic = False,
                   scheduler=None,
                   num_epochs=10,
                   use_mixup=False,
                   mixup_alpha=1.0,
                   corruptor=None,
                   val_corruptor=None,
                   corruption_num = None,
                   mean=None,
                   std=None,
                   normalize_fn=None,
                   denormalize_fn=None,
                   device=device):
    """
    Training loop with validation using evaluation_pipeline.
    
    Best model is determined by lowest validation loss averaged across corruption types.

    Args:
        model: torch.nn.Module
        train_loader, val_loader: DataLoader
        criterion: loss function
        optimizer: optimizer, Can pass None for DeepEnsemble models
        save_model_path: path to save best model
        scheduler: optional lr scheduler (if ReduceLROnPlateau, .step(val_loss) will be called)
        num_epochs: number of epochs
        use_mixup: whether to apply mixup during training
        mixup_alpha: mixup alpha
        corruptor: optional ImageCorruptor instance (applied during training)
        val_corruptor: optional ImageCorruptor instance (applied during validation)
                       If None, uses corruptor instead
        OR use corruption_num to call a corruptor with the method get_corruptor
        mean, std: normalization parameters for evaluation_pipeline
        normalize_fn, denormalize_fn: normalization functions
        device: device string or torch.device

    Returns:
        model (with best val weights), history dict
    """
    from evaluation import evaluation_pipeline
    
    model.to(device) # works for DeepEnsemble and MCDropout models too
    best_w = copy.deepcopy(model.state_dict())
    best_val_loss = float('inf')

    is_ensemble = hasattr(model, 'is_ensemble') and model.is_ensemble

    # If no corruptor is given, but instead a corruption_num, load the corruptor
    if corruptor is None and corruption_num is not None:
        corruptor = get_corruptor(
            number=corruption_num,
            p_corr=0.3,
            mean=mean,
            std=std,
            normalize_fn=normalize_fn,
            denormalize_fn=denormalize_fn
        )
        corruptor.train()

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss_clean": [],
        "val_acc_clean": [],
        "val_loss_corrupted": [],
        "val_acc_corrupted": []
    }

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch_idx, (imgs, labels) in enumerate(pbar):
            imgs = imgs.to(device)
            labels = labels.to(device)

            if not is_ensemble:
                optimizer.zero_grad()

            if use_mixup:
                mixed, y_a, y_b, lam = mixup_data(imgs, labels, mixup_alpha)
                # Apply corruptor after mixup if present
                if corruptor is not None:
                    mixed = corruptor(mixed, y=None)
                
                if is_ensemble:
                    loss_total = 0.0
                    for sub_model, sub_optim in zip(model.models, model.optimizers):
                        sub_model.train()
                        sub_optim.zero_grad()
                        sub_logits = sub_model(mixed)
                        sub_loss = mixup_criterion(criterion, sub_logits, y_a, y_b, lam)
                        sub_loss.backward()
                        sub_optim.step()
                        loss_total += sub_loss.item()
                    loss = loss_total / len(model.models)
                    logits = None
                else:
                    logits = model(mixed)
                    loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
                    loss.backward()
                    optimizer.step()
            else:
                # Apply corruptor before forward pass if present
                if corruptor is not None:
                    imgs = corruptor(imgs, y=labels)
                
                if is_ensemble:
                    loss_total = 0.0
                    for sub_model, sub_optim in zip(model.models, model.optimizers):
                        sub_model.train()
                        sub_optim.zero_grad()
                        sub_logits = sub_model(imgs)
                        sub_loss = criterion(sub_logits, labels)
                        sub_loss.backward()
                        sub_optim.step()
                        loss_total += sub_loss.item()
                    loss = loss_total / len(model.models)
                    with torch.no_grad():
                        logits = model(imgs)
                else:
                    logits = model(imgs)
                    loss = criterion(logits, labels)
                    loss.backward()
                    optimizer.step()

            # Handle loss as either tensor or float
            loss_val = loss.item() if torch.is_tensor(loss) else loss
            running_loss += loss_val * labels.size(0)

            if not use_mixup:
                preds = logits.argmax(dim=1)
                running_correct += (preds == labels).sum().item()

            running_total += labels.size(0)
            
            # Update progress bar with current loss
            current_loss = running_loss / running_total
            pbar.set_postfix({'loss': f'{current_loss:.4f}'})

        # epoch metrics (train)
        train_loss = running_loss / running_total
        train_acc = (running_correct / running_total) if not use_mixup else None

        # validation using evaluation_pipeline
        model.eval()
        
        # Use val_corruptor if provided, otherwise use corruptor
        eval_corruptor = val_corruptor if val_corruptor is not None else corruptor
            
        results = evaluation_pipeline(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            num_classes=10,
            corruptor=eval_corruptor,
            device=device,
            n_bins=15,
            calibration_curve = False,
            stochastic = stochastic,
        )
        
        # Reset corruptor to train mode after evaluation
        if corruptor is not None:
            corruptor.train()
        if val_corruptor is not None:
            val_corruptor.train()
        
        # Extract clean validation metrics
        val_loss_clean = results["normal"]["loss"]
        val_acc_clean = results["normal"]["accuracy"]
        
        # Extract corrupted validation metrics (average across all corruption types)
        corruption_losses = []
        corruption_accs = []
        if "corruption" in results and eval_corruptor is not None:
            for corr_name, corr_data in results["corruption"].items():
                corruption_losses.append(corr_data["metrics"]["loss"])
                corruption_accs.append(corr_data["metrics"]["accuracy"])
            
            val_loss_corrupted = np.mean(corruption_losses)
            val_acc_corrupted = np.mean(corruption_accs)
        else:
            val_loss_corrupted = val_loss_clean
            val_acc_corrupted = val_acc_clean

        # Determine best model by lowest corrupted validation loss
        best_loss_metric = val_loss_corrupted

        # scheduler step: handle ReduceLROnPlateau specially
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(best_loss_metric)
            else:
                scheduler.step()

        # Deep Ensemble models have a method to fetch their save/load paths
        if not save_model_path:
            save_model_path = model.get_savepath(
                dataset = "CIFAR10", data = "weights", aug=aug, mixup=use_mixup, 
                corruption_number=corruption_num)

        # save best and record history
        if best_loss_metric < best_val_loss:
            best_val_loss = best_loss_metric
            best_w = copy.deepcopy(model.state_dict())
            torch.save(best_w, save_model_path)
            print(f"✓ Best model saved (val_loss_corrupted={best_loss_metric:.4f})")

        # record history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss_clean"].append(val_loss_clean)
        history["val_acc_clean"].append(val_acc_clean)
        history["val_loss_corrupted"].append(val_loss_corrupted)
        history["val_acc_corrupted"].append(val_acc_corrupted)

        # Print epoch summary
        train_acc_str = f"{train_acc:.4f}" if train_acc is not None else "N/A"
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"  Train: loss={train_loss:.4f}, acc={train_acc_str}")
        print(f"  Val (clean): loss={val_loss_clean:.4f}, acc={val_acc_clean:.4f}")
        print(f"  Val (corrupted): loss={val_loss_corrupted:.4f}, acc={val_acc_corrupted:.4f}")
        print()

    # load best weights
    model.load_state_dict(best_w)
    return model, history

# -----------------------
# Image Corruption Class
class ImageCorruptor:
    """
    Corruption pipeline.
    If mode == train:
        Applies probabilistic per-example corruption.
        Each input in a batch is corrupted with probability p_corr independently.
        The corruption type applied to each example is also randomly sampled.
    If mode == eval:
        Applies all corruptions to each input.
        Input: (B, num_corruptions, C, H, W) -> output: (B, num_corruptions, C, H, W) 
    
    Args:
        corruption_list: list of (name, params) pairs
            Supported names: 'gaussian_noise', 'gaussian_blur', 'jpeg', 'salt_and_pepper', 'fgsm'
        p_corr: probability of applying corruption to each example (default 1.0 = always corrupt)
        mean/std: dataset normalization (used to clamp values)
        normalize_fn / denormalize_fn: optional, needed for JPEG corruption
        model: optional, required for FGSM
    """
    @torch.no_grad()
    def __init__(self, corruption_list=[], p_corr=0.3, mean=(0.4914,0.4822,0.4465), std=(0.2023,0.1994,0.2010),
                 normalize_fn=None, denormalize_fn=None, model=None):
        self.corruptions = corruption_list
        # backward-compatibility alias used by some code/tests
        self.corruption_list = corruption_list
        self.p_corr = p_corr
        self.mean = mean
        self.std = std
        self.normalize_fn = normalize_fn
        self.denormalize_fn = denormalize_fn
        self.model = model
        self.mode = "train"

        self.mean_t = torch.tensor(mean).view(1, -1, 1, 1)
        self.std_t  = torch.tensor(std).view(1, -1, 1, 1)
        
        # min, max in normalized space (3 std from mean)
        self._norm_min = torch.tensor(mean).view(1, -1, 1, 1) - 3 * torch.tensor(std).view(1, -1, 1, 1)
        self._norm_max = torch.tensor(mean).view(1, -1, 1, 1) + 3 * torch.tensor(std).view(1, -1, 1, 1)

    # toggle training or eval mode.
    def eval(self):
        self.mode = "eval"
    def train(self):
        self.mode = "train"

    def __call__(self, *args, **kwds):
        """Calls the appropriate corruption method based on the mode"""
        if self.mode == "train":
            return self.corrupt_training(*args, **kwds)
        elif self.mode == "eval":
            return self.corrupt_evaluation(*args, **kwds)

    # dispatcher that picks and applies the corruption function
    def apply(self, name, x_subset, params, y = None, indices_for_this_type = None):
        if name == "gaussian_noise":
            return self._gaussian_noise(x_subset, **params)
        elif name == "salt_and_pepper":
            return self._salt_and_pepper(x_subset, **params)
        elif name == "gaussian_blur":
            return self._gaussian_blur(x_subset, **params)
        elif name == "jpeg":
            return self._jpeg(x_subset, **params)
            
        elif name == "brightness":
            return self._brightness(x_subset, **params)
        elif name == "contrast":
            return self._contrast(x_subset, **params)
        elif name == "motion_blur":
            return self._motion_blur(x_subset, **params)
        elif name == "elastic_transform":
            return self._elastic_transform(x_subset, **params)
        elif name == "fog":
            return self._fog(x_subset, **params)
        elif name == "frost":
            return self._frost(x_subset, **params)
        elif name == "occlusion":
            return self._occlusion(x_subset, **params)
        elif name == "fgsm":
            y_subset = y[indices_for_this_type] if (y is not None and indices_for_this_type is not None) else y
            return self._fgsm(x_subset, y=y_subset, **params)
        elif name == "pgd":
            y_subset = y[indices_for_this_type] if (y is not None and indices_for_this_type is not None) else y
            return self._pgd(x_subset, y=y_subset, **params)
        else:
            raise ValueError(f"Unknown corruption: {name}")

    # helpers to convert between normalized and pixel-space
    def _denorm_tensor(self, x):
        if self.denormalize_fn is not None:
            return self.denormalize_fn(x)
        mean_t = self.mean_t.to(x.device)
        std_t = self.std_t.to(x.device)
        return (x * std_t) + mean_t

    def _norm_tensor(self, img):
        if self.normalize_fn is not None:
            return self.normalize_fn(img)
        mean_t = self.mean_t.to(img.device)
        std_t = self.std_t.to(img.device)
        return (img - mean_t) / std_t

    def corrupt_training(self, x, y=None):
        """
        Apply corruptions to batch with per-example probability, to be used for training data augmentation.
        
        Args:
            x: batch of images (B, C, H, W)
            y: optional batch of labels
            
        Returns:
            corrupted batch (B, C, H, W)
        """
        if not self.corruptions:
            return x

        batch_size = x.shape[0]
        out = x.clone()

        label = y.clone() if y is not None else None
        
        # sample a mask for which examples are corrupted. each example is corrupted with chance p_corr
        corruption_mask = torch.rand(batch_size, device=x.device) < self.p_corr
        
        if corruption_mask.sum() == 0:
            return out  # No examples to corrupt
        
        # Get indices of examples to corrupt
        corrupt_indices = torch.where(corruption_mask)[0]
        
        # For each example to corrupt, randomly select a corruption type
        num_corrupts = len(corrupt_indices)
        num_corruption_types = len(self.corruptions)
        
        # Randomly sample corruption type for each example
        corruption_type_indices = torch.randint(0, num_corruption_types, (num_corrupts,), device=x.device)
        
        # Group indices by corruption type for vectorized application
        for corr_type_idx in range(num_corruption_types):
            # Find which examples to apply this corruption type to
            mask = corruption_type_indices == corr_type_idx
            indices_for_this_type = corrupt_indices[mask]
            
            if len(indices_for_this_type) == 0:
                continue
            
            # Get the corruption name and params
            name, params = self.corruptions[corr_type_idx]
            
            # Extract the subset of images for this corruption type
            x_subset = out[indices_for_this_type]
            if y is not None:
                y_subset = label[indices_for_this_type]
            else:
                y_subset = None
            # Apply corruption
            corrupted = self.apply(name, x_subset, params, y_subset, indices_for_this_type)
            
            # Put corrupted images back
            out[indices_for_this_type] = corrupted
        
        return out

    def corrupt_evaluation(self, x, y=None):
        """
        Apply each corruption to the whole batch. To be used for evaluation. (no randomization)
        
        Args:
            x: (B, C, H, W)
            y: (B,) or None

        Returns:
            out: (B, N_corr, C, H, W)
        """
        B, C, H, W = x.shape
        N = len(self.corruptions)
        device = x.device

        if N == 0:
            return x.unsqueeze(1)   # (B,1,C,H,W)

        out = torch.empty((B, N, C, H, W), device=device, dtype=x.dtype)

        for j, (name, params) in enumerate(self.corruptions):

            # Apply corruption vectorized to entire batch
            corrupted = self.apply(name=name,
                                x_subset=x,
                                params=params,
                                y=y,
                                indices_for_this_type=None)

            # Move into output slot j
            out[:, j] = corrupted

        return out
    
    # -------------Corruption functions-------------

    # Simple Corruptions
    def _gaussian_noise(self, x, sigma=0.05):
        noise = torch.randn_like(x) * sigma
        x_noisy = x + noise
        return torch.clamp(x_noisy, self._norm_min.to(x.device), self._norm_max.to(x.device))

    def _salt_and_pepper(self, x, amount=0.02):
        rnd = torch.rand_like(x)
        low_mask = (rnd < amount / 2).to(x.dtype)
        high_mask = (rnd > 1 - amount / 2).to(x.dtype)
        return x * (1 - (low_mask + high_mask)) + self._norm_min.to(x.device) * low_mask + self._norm_max.to(x.device) * high_mask

    def _gaussian_blur(self, x, kernel_size=3, sigma=1.0):
        # torchvision.functional.gaussian_blur expects list of sigmas
        blurred = TF.gaussian_blur(x, kernel_size=kernel_size, sigma=[sigma, sigma])
        return torch.clamp(blurred, self._norm_min.to(x.device), self._norm_max.to(x.device))
        
    def _brightness(self, x, factor=1.0):
        # expects denormalized input for TF functions
        img = self._denorm_tensor(x)
        out = TF.adjust_brightness(img, factor)
        out = self._norm_tensor(out)
        return torch.clamp(out, self._norm_min.to(x.device), self._norm_max.to(x.device))

    def _contrast(self, x, factor=1.0):
        img = self._denorm_tensor(x)
        out = TF.adjust_contrast(img, factor)
        out = self._norm_tensor(out)
        return torch.clamp(out, self._norm_min.to(x.device), self._norm_max.to(x.device))

    def _motion_blur(self, x, kernel_size=7):
        # simple horizontal motion blur kernel
        # Ensure kernel_size is odd and not larger than image
        kernel_size = min(kernel_size, x.shape[-1])
        if kernel_size % 2 == 0:
            kernel_size -= 1
        
        kernel = torch.zeros((kernel_size, kernel_size), device=x.device, dtype=x.dtype)
        kernel[kernel_size // 2, :] = 1.0 / kernel_size
        kernel = kernel.view(1, 1, kernel_size, kernel_size)
        kernel = kernel.repeat(x.shape[1], 1, 1, 1)  # channels
        padding = kernel_size // 2

        blurred = F.conv2d(x, kernel, padding=padding, groups=x.shape[1])
        return torch.clamp(blurred, self._norm_min.to(x.device), self._norm_max.to(x.device))

    # ImageNet-C style corruptions
    def _elastic_transform(self, x, severity=3):
        """
        Simplified ImageNet-C elastic transform.
        Uses vector-field warp on CPU (SciPy), minimal operations.
        """
        # Params from ImageNet-C
        alpha = [20, 30, 40, 50, 60][severity-1]
        sigma = [4, 4, 6, 8, 10][severity-1]

        if ndi is None:
            # SciPy not available, fallback to identity
            return x
        device = x.device
        img = self._denorm_tensor(x).cpu().numpy()  # B,C,H,W
        B, C, H, W = img.shape

        out = []
        for i in range(B):
            im = img[i].transpose(1,2,0)   # H,W,C
            # random fields
            dx = ndi.gaussian_filter(np.random.randn(H, W), sigma, mode="reflect") * alpha
            dy = ndi.gaussian_filter(np.random.randn(H, W), sigma, mode="reflect") * alpha

            xx, yy = np.meshgrid(np.arange(W), np.arange(H))
            indices = (yy + dy).reshape(-1), (xx + dx).reshape(-1)

            warped = np.zeros_like(im)
            for c in range(C):
                warped[..., c] = ndi.map_coordinates(im[..., c], indices, order=1, mode="reflect").reshape(H, W)

            out.append(torch.tensor(warped.transpose(2,0,1)))

        out = torch.stack(out).to(device)
        out = self._norm_tensor(out)
        return torch.clamp(out, self._norm_min.to(device), self._norm_max.to(device))

    def _fog(self, x, severity=3):
        """
        Simplified fog from ImageNet-C: smooth bright veil using blurred noise.
        """
        densities = [0.3, 0.45, 0.6, 0.75, 0.9]
        density = densities[severity-1]

        device = x.device
        img = self._denorm_tensor(x)
        B, C, H, W = img.shape

        # vectorized: generate fog mask per image
        noise = torch.rand(B, 1, H, W, device=device)
        fog = GaussianBlur2d = lambda t: TF.gaussian_blur(t, kernel_size=3, sigma=1.5)
        fog = fog(noise)
        fog = fog / fog.amax(dim=(2,3), keepdim=True)  # normalize
        fog = fog * density

        out = img * (1 - fog) + fog  # blend toward white
        out = self._norm_tensor(out)
        return torch.clamp(out, self._norm_min.to(device), self._norm_max.to(device))

    def _frost(self, x, severity=3):
        """
        Simple frost approximation: bluish noise overlay (vectorized).
        """
        intensities = [0.25, 0.35, 0.45, 0.55, 0.65]
        intensity = intensities[severity-1]

        device = x.device
        img = self._denorm_tensor(x)

        B, C, H, W = img.shape

        # Noise frost pattern
        noise = torch.rand(B, 1, H, W, device=device)
        noise = TF.gaussian_blur(noise, kernel_size=3, sigma=1.0)

        # Frost tint (light blue)
        frost_tint = torch.tensor([0.8, 0.9, 1.0], device=device).view(1,3,1,1)

        frost = noise * frost_tint

        out = img * (1 - intensity) + frost * intensity
        out = self._norm_tensor(out)

        return torch.clamp(out, self._norm_min.to(device), self._norm_max.to(device))

    def _occlusion(self, x, severity=3):
        """
        ImageNet-C style occlusion: single random block, vectorized.
        """
        sizes = [0.1, 0.2, 0.25, 0.3, 0.35]  # fraction of image
        frac = sizes[severity-1]

        device = x.device
        img = self._denorm_tensor(x).clone()

        B, C, H, W = img.shape
        block_w = int(W * frac)
        block_h = int(H * frac)

        for i in range(B):
            x0 = torch.randint(0, W - block_w, (1,)).item()
            y0 = torch.randint(0, H - block_h, (1,)).item()
            img[i, :, y0:y0+block_h, x0:x0+block_w] = 0.0  # black block

        out = self._norm_tensor(img)
        return torch.clamp(out, self._norm_min.to(device), self._norm_max.to(device))

    def _jpeg(self, x, quality=40):
        if (self.denormalize_fn is None) or (self.normalize_fn is None):
            raise RuntimeError("JPEG corruption requires denormalize_fn and normalize_fn.")
        img = self.denormalize_fn(x)
        out_list = []
        for i in range(img.shape[0]):
            arr = (img[i].cpu().numpy().transpose(1,2,0) * 255.0).astype(np.uint8)
            pil = Image.fromarray(arr)
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=int(quality))
            buf.seek(0)
            pil2 = Image.open(buf).convert("RGB")
            arr2 = np.array(pil2).astype(np.float32) / 255.0
            t = torch.from_numpy(arr2.transpose(2,0,1)).to(x.device)
            out_list.append(t)
        out = torch.stack(out_list, dim=0)
        out = self.normalize_fn(out)
        return torch.clamp(out, self._norm_min.to(x.device), self._norm_max.to(x.device))

    # Adversarial Corruptions (require torchattacks)
    def _fgsm(self, x, epsilon=0.03, y=None, model=None):
        """
        FGSM corruption. Uses torchattacks.FGSM 
        Epsilon is in normalized image units (same domain as x).
        """       

        m = model if model is not None else self.model
        if m is None:
            raise ValueError("FGSM requires a model (pass model=... to ImageCorruptor or as argument).")

        with torch.enable_grad():
            atk = torchattacks.FGSM(m, eps=epsilon)
            if y is None:
                adv = atk(x)        # torchattacks infers labels automatically
            else:
                adv = atk(x, y)
        return torch.clamp(adv, self._norm_min.to(x.device), self._norm_max.to(x.device))

    def _pgd(self, x, epsilon=0.03, y=None, model=None, steps=7, alpha=0.01):
        """
        PGD (Projected Gradient Descent) corruption. Uses torchattacks.PGD.
        Epsilon is in normalized image units (same domain as x).
        
        Args:
            x: batch of images (B, C, H, W)
            epsilon: perturbation budget in normalized space
            y: batch of labels (required)
            model: optional model to use (otherwise uses self.model)
            steps: number of PGD steps
            alpha: step size
        
        Returns:
            adversarial examples (B, C, H, W)
        """
        m = model if model is not None else self.model
        if m is None:
            raise ValueError("PGD requires a model (pass model=... to ImageCorruptor or as argument).")
        if y is None:
            raise ValueError("PGD requires labels (y). Cannot be None.")
        
        # Create PGD attack
        with torch.enable_grad():
            atk = torchattacks.PGD(m, eps=epsilon, alpha=alpha, steps=steps)
            adv = atk(x, y)
        
        return torch.clamp(adv, self._norm_min.to(x.device), self._norm_max.to(x.device))
    

# ----------------------- Helper to get predefined corruptors -----------------------
def get_corruptor(number, p_corr=0.3,
    mean= None,
    std=None,
    normalize_fn=None,
    denormalize_fn=None):
    """Returns one of three predefined ImageCorruptor instances based on the input number.
        1: Gaussian Noise, Motion Blur, Brightness, Contrast
        2: Blur, Salt & Pepper, JPEG
        3: Weather & Occlusion
    """
    
    # Corruption List 1: Gaussian Noise, Motion Blur, Brightness, Contrast
    corruption_list1 = [
        ("gaussian_noise", {"sigma": 0.02}),      # light
        ("gaussian_noise", {"sigma": 0.05}),      # medium
        ("gaussian_noise", {"sigma": 0.08}),      # high
        ("motion_blur", {"kernel_size": 5}),      # light
        ("motion_blur", {"kernel_size": 7}),      # medium
        ("motion_blur", {"kernel_size": 9}),      # high
        ("brightness", {"factor": 0.8}),          # light (darker)
        ("brightness", {"factor": 0.6}),          # medium (darker)
        ("brightness", {"factor": 0.4}),          # high (much darker)
        ("contrast", {"factor": 0.7}),            # light
        ("contrast", {"factor": 0.5}),            # medium
        ("contrast", {"factor": 0.3}),            # high
    ]
        
    # Corruption List 2: Blur, Salt & Pepper, JPEG
    corruption_list_2 = [
        ("gaussian_blur", {"kernel_size": 3, "sigma": 0.5}),      # light
        ("gaussian_blur", {"kernel_size": 5, "sigma": 1.0}),      # medium
        ("gaussian_blur", {"kernel_size": 7, "sigma": 1.5}),      # high
        ("salt_and_pepper", {"amount": 0.01}),                    # light
        ("salt_and_pepper", {"amount": 0.03}),                    # medium
        ("salt_and_pepper", {"amount": 0.05}),                    # high
        ("jpeg", {"quality": 90}),                                # light
        ("jpeg", {"quality": 70}),                                # medium
        ("jpeg", {"quality": 50}),                                # high
    ]

    # Corruption List 3: Weather & Occlusion
    corruption_list_3 = [
        ("fog", {"severity": 1}),                                 # light
        ("fog", {"severity": 3}),                                 # medium
        ("fog", {"severity": 5}),                                 # high
        ("frost", {"severity": 1}),                               # light
        ("frost", {"severity": 3}),                               # medium
        ("frost", {"severity": 5}),                               # high
        ("occlusion", {"severity": 1}),                           # light (10% block)
        ("occlusion", {"severity": 3}),                           # medium (25% block)
        ("occlusion", {"severity": 5}),                           # high (35% block)
        ("elastic_transform", {"severity": 1}),                   # light
        ("elastic_transform", {"severity": 3}),                   # medium
        ("elastic_transform", {"severity": 5}),                   # high
    ]

    if number == 1:
        return ImageCorruptor(
        corruption_list=corruption_list1,
        p_corr=p_corr,
        mean=mean,
        std=std,
        normalize_fn=normalize_fn,
        denormalize_fn=denormalize_fn)
    elif number == 2:
        return ImageCorruptor(
        corruption_list=corruption_list_2,
        p_corr=p_corr,
        mean=mean,
        std=std,
        normalize_fn=normalize_fn,
        denormalize_fn=denormalize_fn)
    elif number == 3:
        return ImageCorruptor(
        corruption_list=corruption_list_3,
        p_corr=p_corr,
        mean=mean,
        std=std,
        normalize_fn=normalize_fn,
        denormalize_fn=denormalize_fn)
    else:
        raise ValueError("Invalid corruptor number. Choose 1, 2, or 3.")

def get_eval_corruptor(model, mean= None, std=None, normalize_fn=None, denormalize_fn=None):
    """Returns an ImageCorruptor instance with every corruption present once with high severity for evaluation mode.
        There are 13 corruptions in total. Requires passing a model for adversarial corruptions.
    """
    corruption_list = [
        # From corruption list 1
        ("gaussian_noise", {"sigma": 0.08}),
        ("motion_blur", {"kernel_size": 9}),
        ("brightness", {"factor": 0.7}),
        ("contrast", {"factor": 0.3}),
        # From corruption list 2
        ("gaussian_blur", {"kernel_size": 7, "sigma": 1.5}),
        ("salt_and_pepper", {"amount": 0.05}),
        ("jpeg", {"quality": 50}),
        # From corruption list 3
        ("fog", {"severity": 5}),
        ("frost", {"severity": 5}),
        ("occlusion", {"severity": 5}),
        ("elastic_transform", {"severity": 5}),
        # Adversarial corruptions
        ("fgsm", {"epsilon": 0.03}),
        ("pgd", {"epsilon": 0.03, "steps": 7, "alpha": 0.01})
    ]
    corruptor = ImageCorruptor(model = model,
        corruption_list=corruption_list,
        mean=mean,
        std=std,
        normalize_fn=normalize_fn,
        denormalize_fn=denormalize_fn
    )
    corruptor.eval()
    return corruptor
