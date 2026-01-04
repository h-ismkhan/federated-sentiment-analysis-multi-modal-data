"""
Standalone inference script for Farm models.
Loads saved .pt models and evaluates them on the test set.
"""

import torch
import json
import argparse
import os
from pathlib import Path

from farm.task import Net, load_test_data, custom_collate_fn
from farm.mosi_reg import MOSIDatasetRegression
from torch.utils.data import DataLoader

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_recall_fscore_support
from scipy.stats import pearsonr
import torch.nn.functional as F


def compute_classification_metrics(predictions, labels):
    """
    Compute classification metrics by converting regression outputs to binary classes.
    Positive (>=0) -> 1, Negative (<0) -> 0
    """
    # Convert to binary classes
    binary_preds = np.array([1 if p >= 0 else 0 for p in predictions])
    binary_labels = np.array([1 if l >= 0 else 0 for l in labels])
    
    # Calculate binary accuracy
    binary_acc = np.mean(binary_preds == binary_labels)
    
    # Calculate precision, recall, f1 for both classes
    precision, recall, f1, support = precision_recall_fscore_support(
        binary_labels, binary_preds, average=None, labels=[0, 1], zero_division=0
    )
    
    # Micro-averaged F1 (same as accuracy for binary classification)
    f1_micro = np.mean(binary_preds == binary_labels)
    
    # Macro-averaged F1
    f1_macro = np.mean(f1)
    
    # Sample-averaged F1 (for binary classification, same as micro)
    f1_sample = f1_micro
    
    return {
        'binary_accuracy': float(binary_acc),
        'precision_negative': float(precision[0]),
        'precision_positive': float(precision[1]),
        'recall_negative': float(recall[0]),
        'recall_positive': float(recall[1]),
        'f1_negative': float(f1[0]),
        'f1_positive': float(f1[1]),
        'f1_micro': float(f1_micro),
        'f1_macro': float(f1_macro),
        'f1_sample': float(f1_sample)
    }


def evaluate_model(model, testloader, device):
    """Evaluate model on test set and return all metrics"""
    model = model.to(device)
    model.eval()
    
    loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in testloader:
            text = batch['text']
            audio = batch['audio']
            video = batch['video']
            labels = batch['label'].to(device)
            has_text = batch['has_text']
            has_audio = batch['has_audio']
            has_video = batch['has_video']
            
            predictions, _ = model(text, audio, video, has_text, has_audio, has_video)
            loss += F.mse_loss(predictions, labels).item()
            
            all_preds.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Regression metrics
    mse = loss / len(testloader)
    mae = mean_absolute_error(all_labels, all_preds)
    rmse = np.sqrt(mean_squared_error(all_labels, all_preds))
    
    # Calculate Pearson correlation
    corr, _ = pearsonr(all_labels, all_preds)
    
    # Classification metrics
    classification_metrics = compute_classification_metrics(all_preds, all_labels)
    
    return {
        'mse': float(mse),
        'mae': float(mae),
        'rmse': float(rmse),
        'pearson_corr': float(corr),
        **classification_metrics
    }


def inference_single_model(model_path, missing_config, device):
    """Run inference on a single model"""
    print(f"\n{'='*80}")
    print(f"Loading model: {model_path}")
    print(f"Config: {missing_config}")
    print(f"{'='*80}\n")
    
    # Load model
    model = Net()
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    
    # Load test data
    print("Loading test data...")
    testloader = load_test_data(missing_config=missing_config)
    
    # Evaluate
    print("Evaluating model on test set...")
    metrics = evaluate_model(model, testloader, device)
    
    # Print results
    print(f"\n{'='*80}")
    print(f"TEST SET RESULTS")
    print(f"{'='*80}")
    print(f"Regression Metrics:")
    print(f"  MSE:               {metrics['mse']:.4f}")
    print(f"  MAE:               {metrics['mae']:.4f}")
    print(f"  RMSE:              {metrics['rmse']:.4f}")
    print(f"  Pearson Corr:      {metrics['pearson_corr']:.4f}")
    print(f"\nClassification Metrics (Binary: Positive>=0, Negative<0):")
    print(f"  Binary Accuracy:   {metrics['binary_accuracy']:.4f}")
    print(f"  Precision (Neg):   {metrics['precision_negative']:.4f}")
    print(f"  Precision (Pos):   {metrics['precision_positive']:.4f}")
    print(f"  Recall (Neg):      {metrics['recall_negative']:.4f}")
    print(f"  Recall (Pos):      {metrics['recall_positive']:.4f}")
    print(f"  F1 (Neg):          {metrics['f1_negative']:.4f}")
    print(f"  F1 (Pos):          {metrics['f1_positive']:.4f}")
    print(f"  F1-Micro:          {metrics['f1_micro']:.4f}")
    print(f"  F1-Macro:          {metrics['f1_macro']:.4f}")
    print(f"  F1-Sample:         {metrics['f1_sample']:.4f}")
    print(f"{'='*80}\n")
    
    return metrics


def parse_model_filename(filename):
    """Parse model filename to extract parameters"""
    # Format: results-n_{num_supernodes}-r_{num_rounds}-e_{local_epochs}-{missing_config}.pt
    parts = filename.replace('.pt', '').split('-')
    
    info = {}
    for part in parts:
        if part.startswith('n_'):
            info['num_supernodes'] = int(part[2:])
        elif part.startswith('r_'):
            info['num_rounds'] = int(part[2:])
        elif part.startswith('e_'):
            info['local_epochs'] = int(part[2:])
    
    # Extract missing_config (everything after the last parameter)
    config_start = filename.find(f"e_{info['local_epochs']}-") + len(f"e_{info['local_epochs']}-")
    config_end = filename.rfind('.pt')
    info['missing_config'] = filename[config_start:config_end]
    
    return info


def main():
    parser = argparse.ArgumentParser(description='Run inference on trained Farm models')
    parser.add_argument('--model-path', type=str, required=True,
                       help='Path to the .pt model file or directory containing models')
    parser.add_argument('--config', type=str, default=None,
                       help='Missing config string (e.g., "100_text_100_audio_100_video"). '
                            'If not provided, will be parsed from filename.')
    parser.add_argument('--batch-mode', action='store_true',
                       help='Process multiple models in a directory')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='Device to use (default: cuda:0)')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}\n")
    
    if args.batch_mode:
        # Process all .pt files in directory
        model_dir = Path(args.model_path)
        if not model_dir.is_dir():
            print(f"Error: {model_dir} is not a directory")
            return
        
        pt_files = sorted(model_dir.glob('*.pt'))
        if not pt_files:
            print(f"No .pt files found in {model_dir}")
            return
        
        print(f"\n{'#'*80}")
        print(f"# BATCH INFERENCE MODE")
        print(f"# Found {len(pt_files)} model files")
        print(f"{'#'*80}\n")
        
        for model_path in pt_files:
            try:
                # Parse filename to get config
                model_info = parse_model_filename(model_path.name)
                missing_config = model_info['missing_config']
                
                # Run inference
                metrics = inference_single_model(str(model_path), missing_config, device)
                
                # Save results with same naming convention
                results_filename = str(model_path).replace('.pt', '.json')
                
                results_summary = {
                    'method': 'farm',
                    'num_supernodes': model_info.get('num_supernodes', 'unknown'),
                    'config': missing_config,
                    'num_rounds': model_info.get('num_rounds', 'unknown'),
                    'local_epochs': model_info.get('local_epochs', 'unknown'),
                    'test_metrics': metrics
                }
                
                with open(results_filename, 'w') as f:
                    json.dump(results_summary, f, indent=2)
                
                print(f"Results saved to: {results_filename}\n")
                
            except Exception as e:
                print(f"Error processing {model_path}: {e}\n")
                continue
        
        print(f"\n{'#'*80}")
        print(f"# BATCH INFERENCE COMPLETE")
        print(f"{'#'*80}\n")
    
    else:
        # Single model inference
        model_path = args.model_path
        
        if not os.path.exists(model_path):
            print(f"Error: Model file not found: {model_path}")
            return
        
        # Get config
        if args.config:
            missing_config = args.config
        else:
            # Try to parse from filename
            try:
                model_info = parse_model_filename(Path(model_path).name)
                missing_config = model_info['missing_config']
                print(f"Parsed config from filename: {missing_config}")
            except:
                print("Error: Could not parse config from filename. Please provide --config")
                return
        
        # Run inference
        metrics = inference_single_model(model_path, missing_config, device)
        
        # Save results
        results_filename = model_path.replace('.pt', '.json')
        
        # Try to parse model info for metadata
        try:
            model_info = parse_model_filename(Path(model_path).name)
        except:
            model_info = {}
        
        results_summary = {
            'method': 'farm',
            'num_supernodes': model_info.get('num_supernodes', 'unknown'),
            'config': missing_config,
            'num_rounds': model_info.get('num_rounds', 'unknown'),
            'local_epochs': model_info.get('local_epochs', 'unknown'),
            'test_metrics': metrics
        }
        
        with open(results_filename, 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        print(f"Results saved to: {results_filename}")


if __name__ == "__main__":
    main()
