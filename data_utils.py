"""
Data utilities for EfficientQAT training on VQA datasets
Supports AOKVQA and other VQA formats
"""

import os
import json
import torch
from PIL import Image
from typing import List, Dict, Optional
from torch.utils.data import Dataset, DataLoader
from transformers import AutoProcessor
import datasets
from tqdm import tqdm


class VQADataset(Dataset):
    """
    Dataset class for VQA tasks (AOKVQA, VQAv2, etc.)
    """
    def __init__(
        self,
        questions: List[str],
        image_paths: List[str],
        answers: Optional[List[str]] = None,
        processor = None,
        max_length: int = 2048,
        is_training: bool = True
    ):
        self.questions = questions
        self.image_paths = image_paths
        self.answers = answers
        self.processor = processor
        self.max_length = max_length
        self.is_training = is_training
        
    def __len__(self):
        return len(self.questions)
    
    def __getitem__(self, idx):
        question = self.questions[idx]
        image_path = self.image_paths[idx]
        
        # Load and ensure RGB
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a blank image if loading fails
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        # Create message format for SmolVLM
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question}
                ]
            }
        ]
        
        # Add answer for training
        if self.is_training and self.answers is not None:
            messages.append({
                "role": "assistant",
                "content": [{"type": "text", "text": self.answers[idx]}]
            })
        
        # Process with chat template
        prompt = self.processor.apply_chat_template(
            messages, 
            add_generation_prompt=not self.is_training
        )
        
        # Prepare inputs
        inputs = self.processor(
            text=prompt,
            images=image,
            return_tensors="pt",
            padding='max_length',
            max_length=self.max_length,
            truncation=True
        )
        
        # Squeeze batch dimension
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        
        # Create labels for training
        if self.is_training:
            labels = inputs['input_ids'].clone()
            # Mask padding tokens
            labels[labels == self.processor.tokenizer.pad_token_id] = -100
            inputs['labels'] = labels
        
        return inputs


def load_aokvqa_dataset(
    json_path: str,
    image_dir: str,
    split: str = 'val',
    n_samples: Optional[int] = None,
    prefix: str = "Generate a one word answer for the given image and question"
) -> Dict[str, List]:
    """
    Load AOKVQA dataset from JSON file.
    
    Args:
        json_path: Path to AOKVQA JSON file
        image_dir: Directory containing COCO images
        split: 'train', 'val', or 'test'
        n_samples: Number of samples to load (None = all)
        prefix: Instruction prefix for questions
        
    Returns:
        Dictionary with questions, image_paths, and answers
    """
    print(f"Loading AOKVQA {split} split from {json_path}")
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    if n_samples is not None:
        data = data[:n_samples]
    
    questions = []
    image_paths = []
    answers = []
    
    for item in tqdm(data, desc=f"Processing {split} samples"):
        # Question
        question = prefix + ': ' + item['question']
        questions.append(question)
        
        # Image path
        img_id = item['image_id']
        img_name = f"{img_id:012d}.jpg"
        img_path = os.path.join(image_dir, img_name)
        image_paths.append(img_path)
        
        # Answer (ground truth)
        if 'choices' in item and 'correct_choice_idx' in item:
            correct_idx = item['correct_choice_idx']
            answer = item['choices'][correct_idx]
            answers.append(answer)
        elif 'direct_answers' in item:
            # For VQAv2 format
            answer = item['direct_answers'][0]
            answers.append(answer)
    
    print(f"Loaded {len(questions)} samples")
    
    return {
        'questions': questions,
        'image_paths': image_paths,
        'answers': answers
    }


def create_calibration_dataset(
    processor,
    n_samples: int = 4096,
    dataset_name: str = 'aokvqa',
    data_config: Optional[Dict] = None,
    max_length: int = 2048
) -> VQADataset:
    """
    Create calibration dataset for Block-AP training.
    
    Args:
        processor: HuggingFace processor
        n_samples: Number of calibration samples
        dataset_name: Name of dataset ('aokvqa', 'redpajama', etc.)
        data_config: Configuration dict with paths
        max_length: Maximum sequence length
        
    Returns:
        VQADataset for calibration
    """
    if dataset_name == 'aokvqa':
        # Load AOKVQA training set for calibration
        if data_config is None:
            raise ValueError("data_config must be provided for AOKVQA")
        
        data = load_aokvqa_dataset(
            json_path=data_config['train_json'],
            image_dir=data_config['train_image_dir'],
            split='train',
            n_samples=n_samples
        )
        
        dataset = VQADataset(
            questions=data['questions'],
            image_paths=data['image_paths'],
            answers=data['answers'],
            processor=processor,
            is_training=True,
            max_length=max_length
        )
    
    elif dataset_name == 'redpajama':
        # Placeholder for RedPajama + images
        # You would implement loading multimodal RedPajama here
        raise NotImplementedError("RedPajama dataset not yet implemented")
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return dataset


def create_finetuning_dataset(
    processor,
    train_config: Dict,
    val_config: Optional[Dict] = None,
    n_train_samples: int = 4096,
    n_val_samples: int = 512,
    max_length: int = 2048
) -> tuple:
    """
    Create training and validation datasets for E2E-QP.
    
    Args:
        processor: HuggingFace processor
        train_config: Config dict for training data
        val_config: Config dict for validation data
        n_train_samples: Number of training samples
        n_val_samples: Number of validation samples
        max_length: Maximum sequence length
        
    Returns:
        (train_dataset, val_dataset)
    """
    # Training dataset
    train_data = load_aokvqa_dataset(
        json_path=train_config['json_path'],
        image_dir=train_config['image_dir'],
        split='train',
        n_samples=n_train_samples
    )
    
    train_dataset = VQADataset(
        questions=train_data['questions'],
        image_paths=train_data['image_paths'],
        answers=train_data['answers'],
        processor=processor,
        is_training=True,
        max_length=max_length
    )
    
    # Validation dataset
    val_dataset = None
    if val_config is not None:
        val_data = load_aokvqa_dataset(
            json_path=val_config['json_path'],
            image_dir=val_config['image_dir'],
            split='val',
            n_samples=n_val_samples
        )
        
        val_dataset = VQADataset(
            questions=val_data['questions'],
            image_paths=val_data['image_paths'],
            answers=val_data['answers'],
            processor=processor,
            is_training=True,
            max_length=max_length
        )
    
    return train_dataset, val_dataset


def collate_fn(batch):
    """
    Custom collate function for DataLoader.
    Handles variable-length sequences and images.
    """
    # Stack all tensor inputs
    collated = {}
    
    keys = batch[0].keys()
    
    for key in keys:
        if isinstance(batch[0][key], torch.Tensor):
            tensors = [item[key] for item in batch]
            
            # Check if shapes match
            shapes = [t.shape for t in tensors]
            if all(s == shapes[0] for s in shapes):
                collated[key] = torch.stack(tensors)
            else:
                # Handle variable size tensors (e.g. pixel_values with different num_patches)
                # We assume the first dimension is the variable one
                max_len = max(s[0] for s in shapes)
                
                padded_tensors = []
                for t in tensors:
                    if t.shape[0] < max_len:
                        # Create padding
                        pad_shape = (max_len - t.shape[0],) + t.shape[1:]
                        # Use 0 for padding (works for pixel_values and masks usually)
                        padding = torch.zeros(pad_shape, dtype=t.dtype, device=t.device)
                        padded = torch.cat([t, padding], dim=0)
                        padded_tensors.append(padded)
                    else:
                        padded_tensors.append(t)
                
                collated[key] = torch.stack(padded_tensors)
        else:
            collated[key] = [item[key] for item in batch]
    
    return collated


# Example configuration
AOKVQA_CONFIG_EXAMPLE = {
    'train_json': '/path/to/aokvqa_v1p0_train.json',
    'train_image_dir': '/path/to/coco/train2017/',
    'val_json': '/path/to/aokvqa_v1p0_val.json',
    'val_image_dir': '/path/to/coco/val2017/',
}


if __name__ == "__main__":
    print("Data utilities for EfficientQAT")
    print("\nExample usage:")
    print("  # Load processor")
    print("  processor = AutoProcessor.from_pretrained('HuggingFaceTB/SmolVLM-Instruct')")
    print("  ")
    print("  # Create calibration dataset for Block-AP")
    print("  calib_dataset = create_calibration_dataset(")
    print("      processor, n_samples=4096, dataset_name='aokvqa',")
    print("      data_config=AOKVQA_CONFIG")
    print("  )")
    print("  ")
    print("  # Create training dataset for E2E-QP")
    print("  train_ds, val_ds = create_finetuning_dataset(")
    print("      processor, train_config=TRAIN_CFG, val_config=VAL_CFG")
    print("  )")
