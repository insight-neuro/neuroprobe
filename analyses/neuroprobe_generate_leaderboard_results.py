from __future__ import annotations

### PARSE ARGUMENTS ###
import argparse
import json
import os
import time
from typing import Any, Dict, List

parser = argparse.ArgumentParser(description='Export v0.1 leaderboard submissions')
parser.add_argument('--split_type', type=str, default='CrossSession',
                    help='Split type to use (WithinSession or CrossSession or CrossSubject)')
parser.add_argument('--neuroprobe-version', required=True,
                    help='Exact v0.1 package used to evaluate these models, e.g. 0.1.8')
args = parser.parse_args()
split_type = args.split_type

metric = 'AUROC' # 'AUROC'
assert metric == 'AUROC', 'Metric must be AUROC; no other metric is supported'

### DEFINE MODELS ###

# Map split_type to leaderboard folder name
split_type_mapping = {
    'WithinSession': 'Within-Session',
    'CrossSession': 'Cross-Session',
    'CrossSubject': 'Cross-Subject'
}

models: List[Dict[str, Any]] = [
    {
        'name': 'Linear (raw voltage)',
        'short_name': 'Linear (voltage)',
        'color_palette': 'viridis',
        'eval_results_path': f'./data/eval_results_lite_{split_type}/linear_voltage/',
        'description': 'Linear regression model using raw voltage signals',
        'author': 'Andrii Zahorodnii',
        'organization': 'MIT',
        'organization_url': 'https://mit.edu'
    },
    {
        'name': 'Linear (spectrogram)',
        'short_name': 'Linear (spectrogram)',
        'color_palette': 'viridis', 
        'eval_results_path': f'./data/eval_results_lite_{split_type}/linear_stft_abs_nperseg512_poverlap0.75_maxfreq150/',
        'description': 'Linear regression model using spectrogram features',
        'author': 'Andrii Zahorodnii',
        'organization': 'MIT',
        'organization_url': 'https://mit.edu'
    },
    {
        'name': 'Linear (Laplacian re-referencing + spectrogram)',
        'short_name': 'Linear (Laplacian+spectrogram)',
        'color_palette': 'viridis', 
        'eval_results_path': f'./data/eval_results_lite_{split_type}/linear_laplacian-stft_abs_nperseg512_poverlap0.75_maxfreq150/',
        'description': 'Linear regression model using Laplacian re-referencing and spectrogram features',
        'author': 'Andrii Zahorodnii',
        'organization': 'MIT',
        'organization_url': 'https://mit.edu'
    },
    {
        'name': 'BrainBERT (untrained; frozen; off-the-shelf; per-window STFT z-scoring)',
        'short_name': 'BrainBERT (untrained; frozen; off-the-shelf)',
        'color_palette': 'viridis', 
        'eval_results_path': f'./data/new_models_eval_results/brainbert/eval_results_{split_type}/brainbert_randomly_initialized_keepall/',
        'pad_x': 1,
        'description': 'BrainBERT model with random initialization, frozen weights. . This model was taken off-the-shelf and had per-window STFT z-scoring.',
        'author': 'Andrii Zahorodnii',
        'organization': 'MIT',
        'organization_url': 'https://mit.edu'
    },
    {
        'name': 'BrainBERT (frozen; off-the-shelf; per-window STFT z-scoring)',
        'short_name': 'BrainBERT (frozen; off-the-shelf)',
        'color_palette': 'viridis', 
        'eval_results_path': f'./data/new_models_eval_results/brainbert/eval_results_{split_type}/brainbert_keepall/',
        'description': 'BrainBERT model with pretrained weights, frozen (Wang et al. 2023). This model was taken off-the-shelf and had per-window STFT z-scoring.',
        'author': 'Andrii Zahorodnii',
        'organization': 'MIT',
        'organization_url': 'https://mit.edu'
    },
    {
        'name': 'PopulationTransformer (off-the-shelf; per-window STFT z-scoring)',
        'short_name': 'PopulationTransformer (off-the-shelf; per-window STFT z-scoring)',
        'color_palette': 'viridis', 
        'eval_results_path': f'./data/new_models_eval_results/popt_lite/eval_results_{split_type}/',
        'pad_x': 1,
        'description': 'PopulationTransformer model (Chau et al. 2024). This model was taken off-the-shelf and had per-window STFT z-scoring.',
        'author': 'Andrii Zahorodnii',
        'organization': 'MIT',
        'organization_url': 'https://mit.edu'
    },
]

### DEFINE TASK NAME MAPPING ###

task_name_mapping = {
    'onset': 'Sentence Onset',
    'speech': 'Speech',
    'volume': 'Volume', 
    'delta_volume': 'Delta Volume',
    'pitch': 'Voice Pitch',

    'word_index': 'Word Position',
    'word_gap': 'Inter-word Gap',
    'gpt2_surprisal': 'GPT-2 Surprisal',
    'word_head_pos': 'Head Word Position',
    'word_part_speech': 'Part of Speech',

    'word_length': 'Word Length',
    'global_flow': 'Global Optical Flow',
    'local_flow': 'Local Optical Flow',
    'frame_brightness': 'Frame Brightness',
    'face_num': 'Number of Faces',
    
    # 'delta_pitch': 'Delta Pitch',
    # 'speaker': 'Speaker Identity',
    # 'global_flow_angle': 'Global Flow Angle',
    # 'local_flow_angle': 'Local Flow Angle',
}

NEUROPROBE_LITE_SUBJECT_TRIALS = [
    (1, 1), (1, 2),
    (2, 0), (2, 4),
    (3, 0), (3, 1),
    (4, 0), (4, 1),
    (7, 0), (7, 1),
    (10, 0), (10, 1)
]
DS_DM_TRAIN_SUBJECT_ID = 2

subject_trials = NEUROPROBE_LITE_SUBJECT_TRIALS
if split_type == 'CrossSubject':
    subject_trials = [(s, t) for s, t in subject_trials if s != DS_DM_TRAIN_SUBJECT_ID]

for model in models:
    if 'short_name' not in model:
        model['short_name'] = model['name'] # if short_name is not defined, use the full name

### DEFINE RESULT PARSING FUNCTIONS ###

def parse_results_for_leaderboard(model: Dict[str, Any]) -> Dict[str, Any]:
    """Parse results and return in leaderboard format for each task"""
    leaderboard_results = {}
    
    for task in task_name_mapping.keys():
        # Create the leaderboard format for this task
        task_result = {
            "model_name": model['name'],
            "description": model['description'],
            "author": model['author'],
            "organization": model['organization'],
            "organization_url": model['organization_url'],
            "timestamp": int(time.time()),
            "evaluation_results": {}
        }
        
        for subject_id, trial_id in subject_trials:
            session_key = f'btbank{subject_id}_{trial_id}'
            filename = model['eval_results_path'] + f'population_btbank{subject_id}_{trial_id}_{task}.json'
            
            if not os.path.exists(filename):
                print(f"Warning: File {filename} not found, skipping...")
                continue

            try:
                with open(filename, 'r') as json_file:
                    data = json.load(json_file)
            except json.JSONDecodeError as e:
                # Try parsing without the last character in case of truncation
                try:
                    with open(filename, 'r') as json_file:
                        content = json_file.read()
                        if content:
                            # Remove last character and try parsing again
                            data = json.loads(content[:-1])
                            # Save the corrected content back to the file
                            with open(filename, 'w') as json_file:
                                json.dump(data, json_file, indent=4)
                            print(f"Saved corrected JSON back to {filename}")
                        else:
                            print(f"Warning: Empty file {filename}, skipping...")
                            continue
                except (json.JSONDecodeError, Exception) as e2:
                    print(f"Warning: Still invalid JSON in file {filename} after removing last character: {e2}")
                    continue
            
            # Extract the evaluation results for this session
            session_data = data['evaluation_results'][session_key]['population']
            
            # Use the appropriate time window
            if 'one_second_after_onset' in session_data:
                time_window_data = session_data['one_second_after_onset']
            else:
                time_window_data = session_data['whole_window']  # for BrainBERT only
            
            # Format the results for leaderboard
            task_result["evaluation_results"][session_key] = {
                "population": {
                    "one_second_after_onset": {
                        "time_bin_start": time_window_data.get('time_bin_start', 0.0),
                        "time_bin_end": time_window_data.get('time_bin_end', 1.0),
                        "folds": time_window_data['folds']
                    }
                }
            }
        
        leaderboard_results[task] = task_result
    
    return leaderboard_results

def save_leaderboard_results(model: Dict[str, Any], leaderboard_results: Dict[str, Any]) -> None:
    """Save results in leaderboard format"""
    # Create model directory
    leaderboard_name = model['name'].replace(' ', '_').replace('(', '').replace(')', '').replace('+', '').replace('-', '').replace('*', '').replace('/', '').replace('\\', '').replace('|', '').replace('"', '').replace("'", '').replace('`', '').replace('~', '').replace('!', '').replace('@', '').replace('#', '').replace('$', '').replace('%', '').replace('^', '').replace('&', '').replace('(', '').replace(')', '').replace('{', '').replace('}', '').replace('[', '').replace(']', '').replace(':', '').replace(';', '').replace(',', '').replace('.', '').replace('<', '').replace('>', '').replace('?', '').replace(' ', '_')
    leaderboard_name = leaderboard_name.replace('__', '_')
    timestamp = int(time.time())
    date_str = time.strftime("%d_%m_%Y", time.localtime(timestamp))
    model_dir = f"leaderboard_upd/v0.1/{leaderboard_name}_Andrii_Zahorodnii_{date_str}"
    split_dir = f"{model_dir}/{split_type_mapping[split_type]}"
    
    os.makedirs(split_dir, exist_ok=True)
    
    # Save each task result as a separate JSON file
    for task, task_result in leaderboard_results.items():
        filename = f"{split_dir}/population_{task}.json"
        with open(filename, 'w') as f:
            json.dump(task_result, f, indent=2)
        print(f"Saved {filename}")
    
    # Create metadata.json
    metadata = {
        "neuroprobe_version": args.neuroprobe_version,
        "model_name": model['name'],
        "description": model['description'],
        "author": model['author'],
        "organization": model['organization'],
        "organization_url": model['organization_url'],
        "timestamp": timestamp
    }
    
    metadata_filename = f"{model_dir}/metadata.json"
    with open(metadata_filename, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved {metadata_filename}")
    
    # Create PUBLICATION.bib placeholder
    bib_content = f"""TO BE FILLED"""
    
    bib_filename = f"{model_dir}/PUBLICATION.bib"
    with open(bib_filename, 'w') as f:
        f.write(bib_content)
    print(f"Saved {bib_filename}")
    
    # Create ATTESTATION.txt
    attestation_content = """TO BE FILLED"""
    
    # attestation_filename = f"{model_dir}/ATTESTATION.txt"
    # with open(attestation_filename, 'w') as f:
    #     f.write(attestation_content)
    # print(f"Saved {attestation_filename}")

# Process each model
for model in models:
    print(f"Processing model: {model['name']}")
    leaderboard_results = parse_results_for_leaderboard(model)
    save_leaderboard_results(model, leaderboard_results)
    print(f"Completed processing for {model['name']}\n")

print(f"All models processed successfully for split type: {split_type}")
print(f"Results saved in leaderboard format under: leaderboard_upd/v0.1/")
