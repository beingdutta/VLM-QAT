"""
Evaluation Script for Quantized SmolVLM on VQA Tasks
Supports AOKVQA and other VQA benchmarks
"""

import os
import json
import torch
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm
from typing import List, Dict
from torch.utils.data import DataLoader

from transformers import AutoProcessor, Idefics3ForConditionalGeneration
from data_utils import load_aokvqa_dataset, VQADataset, collate_fn

# Evaluation metrics
from bert_score import score as bert_score
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate Quantized SmolVLM')
    
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to quantized model checkpoint')
    parser.add_argument('--test_json', type=str, required=True,
                       help='Path to test JSON file')
    parser.add_argument('--test_image_dir', type=str, required=True,
                       help='Path to test images directory')
    parser.add_argument('--output_file', type=str, default='evaluation_results.json',
                       help='Output file for results')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size for evaluation')
    parser.add_argument('--max_new_tokens', type=int, default=20,
                       help='Maximum new tokens to generate')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='Device to use')
    parser.add_argument('--n_samples', type=int, default=None,
                       help='Number of samples to evaluate (None = all)')
    
    return parser.parse_args()


class VQAEvaluator:
    """Evaluator for VQA tasks with multiple metrics"""
    
    def __init__(self, device='cuda'):
        self.device = device
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'], 
            use_stemmer=True
        )
    
    def exact_match_accuracy(self, predictions: List[str], 
                            ground_truth: List[str]) -> float:
        """Compute exact match accuracy"""
        correct = sum(
            pred.strip().lower() == gt.strip().lower() 
            for pred, gt in zip(predictions, ground_truth)
        )
        return 100.0 * correct / len(predictions)
    
    def compute_bert_score(self, predictions: List[str], 
                          ground_truth: List[str]) -> Dict:
        """Compute BERTScore metrics"""
        logger.info("Computing BERTScore...")
        P, R, F1 = bert_score(
            predictions, ground_truth, 
            lang="en", verbose=False, device=self.device
        )
        
        return {
            'bert_precision': np.round(np.mean(P.tolist()), 4),
            'bert_recall': np.round(np.mean(R.tolist()), 4),
            'bert_f1': np.round(np.mean(F1.tolist()), 4)
        }
    
    def compute_bleu_score(self, predictions: List[str], 
                          ground_truth: List[str]) -> float:
        """Compute BLEU-1 score"""
        logger.info("Computing BLEU score...")
        weights = [1.0, 0.0, 0.0, 0.0]
        smoothing = SmoothingFunction().method1
        
        scores = [
            sentence_bleu([gt], pred, weights=weights, 
                         smoothing_function=smoothing)
            for gt, pred in zip(ground_truth, predictions)
        ]
        
        return np.round(np.mean(scores), 4)
    
    def compute_rouge_scores(self, predictions: List[str], 
                            ground_truth: List[str]) -> Dict:
        """Compute ROUGE scores"""
        logger.info("Computing ROUGE scores...")
        rouge1_scores, rouge2_scores, rougeL_scores = [], [], []
        
        for pred, gt in zip(predictions, ground_truth):
            scores = self.rouge_scorer.score(gt, pred)
            rouge1_scores.append(scores['rouge1'].fmeasure)
            rouge2_scores.append(scores['rouge2'].fmeasure)
            rougeL_scores.append(scores['rougeL'].fmeasure)
        
        return {
            'rouge1': np.round(np.mean(rouge1_scores) * 100, 2),
            'rouge2': np.round(np.mean(rouge2_scores) * 100, 2),
            'rougeL': np.round(np.mean(rougeL_scores) * 100, 2)
        }
    
    def evaluate_all(self, predictions: List[str], 
                    ground_truth: List[str]) -> Dict:
        """Run all evaluation metrics"""
        logger.info("Running comprehensive evaluation...")
        
        results = {
            'exact_match': self.exact_match_accuracy(predictions, ground_truth),
            'bleu1': self.compute_bleu_score(predictions, ground_truth) * 100,
        }
        
        # BERTScore
        bert_results = self.compute_bert_score(predictions, ground_truth)
        results.update({
            f'{k}_percent': v * 100 for k, v in bert_results.items()
        })
        
        # ROUGE
        rouge_results = self.compute_rouge_scores(predictions, ground_truth)
        results.update(rouge_results)
        
        return results


def generate_answers(model, processor, dataset, args):
    """Generate answers for all questions in dataset"""
    
    model.eval()
    model.to(args.device)
    
    generated_answers = []
    
    logger.info(f"Generating answers for {len(dataset)} samples...")
    
    with torch.no_grad():
        for i in tqdm(range(len(dataset))):
            # Get sample
            question = dataset.questions[i]
            image_path = dataset.image_paths[i]
            
            # Load image
            try:
                image = Image.open(image_path).convert('RGB')
            except Exception as e:
                logger.warning(f"Error loading image {image_path}: {e}")
                generated_answers.append("")
                continue
            
            # Create message
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": question}
                    ]
                }
            ]
            
            # Prepare inputs
            prompt = processor.apply_chat_template(
                messages, 
                add_generation_prompt=True
            )
            inputs = processor(
                text=prompt, 
                images=image, 
                return_tensors="pt"
            )
            inputs = {k: v.to(args.device) for k, v in inputs.items()}
            
            # Generate
            generated_ids = model.generate(
                **inputs, 
                max_new_tokens=args.max_new_tokens
            )
            generated_text = processor.decode(
                generated_ids[0], 
                skip_special_tokens=True
            )
            
            # Extract answer (after "Assistant:")
            if 'Assistant:' in generated_text:
                answer = generated_text.split('Assistant:')[1].strip()
            else:
                answer = generated_text.strip()
            
            generated_answers.append(answer)
    
    return generated_answers


def main():
    args = parse_args()
    
    logger.info("="*80)
    logger.info("SmolVLM Quantized Model Evaluation")
    logger.info("="*80)
    logger.info(f"Model: {args.model_path}")
    logger.info(f"Test data: {args.test_json}")
    logger.info("="*80)
    
    # Load model and processor
    logger.info("Loading model and processor...")
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = Idefics3ForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        device_map=args.device
    )
    logger.info("Model loaded successfully")
    
    # Load test data
    logger.info("Loading test dataset...")
    test_data = load_aokvqa_dataset(
        json_path=args.test_json,
        image_dir=args.test_image_dir,
        split='val',
        n_samples=args.n_samples
    )
    
    # Create dataset (for easier access)
    test_dataset = VQADataset(
        questions=test_data['questions'],
        image_paths=test_data['image_paths'],
        answers=test_data['answers'],
        processor=processor,
        is_training=False
    )
    
    logger.info(f"Loaded {len(test_dataset)} test samples")
    
    # Generate answers
    predictions = generate_answers(model, processor, test_dataset, args)
    ground_truth = test_data['answers']
    
    # Save predictions
    predictions_file = args.output_file.replace('.json', '_predictions.json')
    with open(predictions_file, 'w') as f:
        json.dump({
            'predictions': predictions,
            'ground_truth': ground_truth,
            'questions': test_data['questions']
        }, f, indent=2)
    logger.info(f"Predictions saved to {predictions_file}")
    
    # Evaluate
    evaluator = VQAEvaluator(device=args.device)
    results = evaluator.evaluate_all(predictions, ground_truth)
    
    # Print results
    logger.info("\n" + "="*80)
    logger.info("EVALUATION RESULTS")
    logger.info("="*80)
    for metric, value in results.items():
        logger.info(f"{metric:20s}: {value:.2f}")
    logger.info("="*80)
    
    # Save results
    output_data = {
        'model_path': args.model_path,
        'test_json': args.test_json,
        'n_samples': len(predictions),
        'metrics': results
    }
    
    with open(args.output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    logger.info(f"\nResults saved to {args.output_file}")


if __name__ == "__main__":
    main()
