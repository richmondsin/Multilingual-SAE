import os
import json
import csv
from tqdm import tqdm
from multiprocessing import Pool
import torch

# Parent folder path containing all layer folders
parent_folder_path = "./gemma-2-2b-gemmascope-res-16k/"

# Function to dynamically set the output file based on window sizes
def get_output_file_path(token_window_size, word_window_size, char_window_size):
    return f'./all_layers_output_window_{token_window_size}_{word_window_size}_{char_window_size}.csv'

def process_file(file_path, token_window_size, word_window_size, char_window_size):
    MAX_PHRASE_LENGTH = 500  # Maximum length for the word-based phrase window

    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)

    results = []
    for entry in data:
        layer_number = int(entry["layer"].split('-')[0])
        index_number = entry["index"]

        entry["activations"].sort(key=lambda x: x["maxValue"], reverse=True)
        unique_activations = []
        seen_activations = set()

        for activation in entry["activations"]:
            activation_id = (activation["maxValue"], tuple(activation["tokens"]))
            if activation_id not in seen_activations:
                seen_activations.add(activation_id)
                unique_activations.append(activation)

        entry["activations"] = unique_activations

        if entry["activations"]:
            first_max_value = entry["activations"][0]["maxValue"]
            threshold = 0.8 * first_max_value
        else:
            continue

        seq_num = 0
        for activation in entry["activations"]:
            if activation["maxValue"] >= threshold:
                sentence = ''.join(token.replace('▁', ' ') for token in activation["tokens"]).strip()
                tokens = activation["tokens"]
                max_value_token_index = activation["maxValueTokenIndex"]

                # Step 1: Token-based window
                start_idx = max(0, max_value_token_index - token_window_size)
                end_idx = min(len(tokens), max_value_token_index + token_window_size + 1)
                phrase_window_token = ''.join(token.replace('▁', ' ') for token in tokens[start_idx:end_idx]).strip()

                if not phrase_window_token:
                    continue

                # Step 2: Word-based window
                words = phrase_window_token.split()
                middle_word_index = len(words) // 2
                word_start_idx = max(0, middle_word_index - word_window_size)
                word_end_idx = min(len(words), middle_word_index + word_window_size + 1)
                final_phrase_window_word = ' '.join(words[word_start_idx:word_end_idx])

                # Step 3: Char-based window (fallback for long word-based window)
                if len(final_phrase_window_word) > MAX_PHRASE_LENGTH:
                    chars = list(final_phrase_window_word)
                    middle_char_index = len(chars) // 2
                    char_start_idx = max(0, middle_char_index - char_window_size)
                    char_end_idx = min(len(chars), middle_char_index + char_window_size + 1)
                    final_phrase_window = ''.join(chars[char_start_idx:char_end_idx])
                else:
                    final_phrase_window = final_phrase_window_word  # Use word-based window

                max_value = activation["maxValue"]
                max_value_token = activation["tokens"][max_value_token_index]

                results.append([
                    layer_number,
                    index_number,
                    sentence,
                    max_value,
                    seq_num,
                    max_value_token_index,
                    max_value_token,
                    final_phrase_window,  # Final phrase window
                ])
                seq_num += 1
            else:
                break

    return results

def process_layer(chunk, token_window_size, word_window_size, char_window_size):
    """
    Process all files in the given chunk of layer folders.
    """
    layer_results = []
    for layer_folder in chunk:
        file_list = [f for f in os.listdir(layer_folder) if f.endswith('.json')]
        for filename in tqdm(file_list, desc=f"Processing {os.path.basename(layer_folder)}", unit="file"):
            file_path = os.path.join(layer_folder, filename)
            layer_results.extend(process_file(file_path, token_window_size, word_window_size, char_window_size))
    return layer_results

def process_all_layers_parallel(token_window_size, word_window_size, char_window_size):
    """
    Process all layers in parallel using multiple GPUs.
    """
    layer_folders = [os.path.join(parent_folder_path, f"{layer}-gemmascope-res-16k") for layer in range(26)]
    gpu_count = torch.cuda.device_count()
    
    # Distribute layers across available GPUs
    chunks = [layer_folders[i::gpu_count] for i in range(gpu_count)]

    # Use multiprocessing to parallelize processing
    with Pool(gpu_count) as pool:
        results = pool.starmap(process_layer, [(chunk, token_window_size, word_window_size, char_window_size) for chunk in chunks])

    # Combine all results and save to CSV
    all_results = [result for sublist in results for result in sublist]
    all_results.sort(key=lambda x: (int(x[1]), int(x[4])))

    output_file = get_output_file_path(token_window_size, word_window_size, char_window_size)
    with open(output_file, mode='w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow([
            "Layer Number", "Index Number", "Sentence_en", "original_MaxValue_en",
            "Sequence", "MaxValueTokenIndex_en", "MaxValueToken_en",
            "phraseWindow_en"
        ])
        writer.writerows(all_results)

    print(f"Data for all layers written to {output_file}")

if __name__ == "__main__":
    token_window_size = 40  # Fixed token window size
    word_window_size = 30   # Fixed word window size
    char_window_sizes = [150, 200, 250]  # List of char window sizes to test

    for char_window_size in char_window_sizes:
        print(f"Processing with token window size: {token_window_size}, word window size: {word_window_size}, char window size: {char_window_size}")
        process_all_layers_parallel(token_window_size, word_window_size, char_window_size)