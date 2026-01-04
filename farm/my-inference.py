"""
Standalone inference script for Farm models.
Loads saved .pt models and evaluates them on the test set.
"""

import torch
import json
import argparse
import numpy as np
from task import Net, load_test_data, test_final

def convert_to_python_types(obj):
    """Recursively convert numpy types to Python native types for JSON serialization"""
    if isinstance(obj, dict):
        return {key: convert_to_python_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_python_types(item) for item in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj
    
def main(model_path, run_id):
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    model = Net()
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)

    missing_configs = [
        "20_text_100_audio_20_video",          
        "20_text_100_audio_100_video", 
        "complex_20_20_20_10_10_10_10",            
        "100_text_100_audio_100_video", 
        "100_text_20_audio_100_video", 
        "100_text_100_audio_20_video", 
        "20_text_20_audio_100_video", 
        "100_text_20_audio_20_video"
    ]

    my_seeds = [
        42, 123, 256, 512, 1024,
        2048, 3141, 5000, 7777, 9999,
        12345, 54321, 11111, 22222, 33333,
        44444, 55555, 66666, 77777, 88888,
        99999, 13579, 24680, 31415, 27182,
        16180, 86753, 10101, 20202, 30303
    ]

    for missing_config in missing_configs:
        
        seed = my_seeds[run_id - 1]

        filename_base = f"results-inference-{missing_config}-{run_id}"
        results_filename = f"{filename_base}.json"
        
        final_model = Net()
        final_model.load_state_dict(state_dict)
        final_model.to(device)
        
        # Load test data with same missing config
        testloader = load_test_data(seed, missing_config=missing_config)
        
        # Evaluate on test set
        test_metrics = test_final(final_model, testloader, device)
        
        # Save test results - Convert numpy types to Python native types
        import json
        results_summary = {
            'pt-name': model_path,
            'config': missing_config,
            'run-id': run_id,
            'test_metrics': convert_to_python_types(test_metrics)  # Convert here!
        }
        
        with open(results_filename, 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        print(f"\nTest results saved to: {results_filename}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run inference on trained Farm models')
    parser.add_argument('--model-path', type=str, required=True,
                       help='Path to the .pt model file or directory containing models')
    parser.add_argument('--run-id', type=int, required=True,
                       help='Path to the .pt model file or directory containing models')
    args = parser.parse_args()
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}\n")
    
    run_id:int = args.run_id
    
    model_dir = Path(args.model_path)
    if not model_dir.is_dir():
        print(f"Error: {model_dir} is not a directory")
    else:
        main(model_dir, run_id)