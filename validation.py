from engine import ImageCorruptor


def get_corruptor(number, p_corr=0.3,
    mean= None,
    std=None,
    normalize_fn,
    denormalize_fn):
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
        p_corr=0.3,
        mean=mean,
        std=std,
        normalize_fn=normalize_fn,
        denormalize_fn=denormalize_fn)
    elif number == 2:
        return   ImageCorruptor(
        corruption_list=corruption_list_2,
        p_corr=0.3,
        mean=mean,
        std=std,
        normalize_fn=normalize_fn,
        denormalize_fn=denormalize_fn)
    elif number == 3:
        return ImageCorruptor(
        corruption_list=corruption_list_3,
        p_corr=0.3,
        mean=mean,
        std=std,
        normalize_fn=normalize_fn,
        denormalize_fn=denormalize_fn)
    else:
        raise ValueError("Invalid corruptor number. Choose 1, 2, or 3.")

