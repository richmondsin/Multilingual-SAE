import pandas as pd
from collections import defaultdict
import ctranslate2
import transformers
from tqdm import tqdm
import torch
from multiprocessing import Pool
import time

# Define paths to each language model
model_paths = {
    "zh": "/home/richmond/opus-mt-en-zh",
    "ru": "/home/richmond/opus-mt-en-ru",
    "es": "/home/richmond/opus-mt-en-es",
    "it": "/home/richmond/opus-mt-en-it",
    "id": "/home/richmond/opus-mt-en-id",
    "ca": "/home/richmond/opus-mt-en-ca",
    "ml": "/home/richmond/opus-mt-en-ml",
    "mr": "/home/richmond/opus-mt-en-mr",
    "hi": "/home/richmond/opus-mt-en-hi",
}

# Cache for reusing translations of common phrases
translation_cache = defaultdict(dict)

# Function to batch translate a list of phrases from a smaller DataFrame chunk
def translate_token_batch(chunk, model_path, lang_code, batch_size=256, gpu_id=0):
    # Translator setup
    translator = ctranslate2.Translator(model_path, 
                                        device="cuda", 
                                        device_index=gpu_id, 
                                        compute_type="int8")
    tokenizer = transformers.AutoTokenizer.from_pretrained(f"Helsinki-NLP/{model_path.split('/')[-1]}")

    # Process in batches with a progress bar
    translated_phrases = []
    chunk = chunk.reset_index(drop=True)  # Reset index for correct batching

    with tqdm(total=len(chunk), desc=f"Translating {lang_code}", unit="phrase") as pbar:
        for i in range(0, len(chunk), batch_size):
            batch = chunk['phraseWindow_en'][i:i + batch_size].tolist()
            
            # Reuse cache if possible
            uncached_tokens = [t for t in batch if t not in translation_cache[lang_code]]
            tokenized_inputs = [tokenizer.convert_ids_to_tokens(tokenizer.encode(t)) for t in uncached_tokens]

            results = translator.translate_batch(tokenized_inputs)

            for token, result in zip(uncached_tokens, results):
                if result.hypotheses:
                    target_tokens = result.hypotheses[0]
                    translated_text = tokenizer.decode(tokenizer.convert_tokens_to_ids(target_tokens))
                else:
                    translated_text = ""
                translation_cache[lang_code][token] = translated_text

            # Append translations, filling in from the cache if available
            translated_phrases.extend([translation_cache[lang_code][t] for t in batch])
            pbar.update(len(batch))

    chunk[f'phraseWindow_{lang_code}'] = translated_phrases
    return chunk

# Function to process a chunk of DataFrame rows
def translate_chunk(chunk, model_paths, gpu_id):
    for lang_code, model_path in model_paths.items():
        print(f"Starting translation for {lang_code} on GPU {gpu_id}...")
        start_time = time.time()
        chunk = translate_token_batch(chunk, model_path, lang_code, batch_size=256, gpu_id=gpu_id)
        elapsed_time = time.time() - start_time
        print(f"Finished translation for {lang_code} on GPU {gpu_id} in {elapsed_time:.2f} seconds.")
    return chunk

# Main function to split data across GPUs and run in parallel
def translate_phrases_parallel(df, model_paths):
    num_gpus = torch.cuda.device_count()
    chunks = [df.iloc[i::num_gpus].copy() for i in range(num_gpus)]  # Split DataFrame into chunks per GPU

    # Run parallel translation using multiprocessing
    with Pool(num_gpus) as pool:
        results = pool.starmap(translate_chunk, [(chunk, model_paths, gpu_id) for gpu_id, chunk in enumerate(chunks)])

    # Concatenate all processed chunks
    translated_df = pd.concat(results, axis=0).sort_index()  # Restore original order
    return translated_df

if __name__ == "__main__":
    # Input and output file paths including window size
    input_csv_path = f'./all_layers_output_window_50_50_200.csv'
    output_csv_path = f'./translated_output_final.csv'

    # Load input CSV
    df = pd.read_csv(input_csv_path)

    # Perform the translation
    translated_df = translate_phrases_parallel(df, model_paths)

    # Save to CSV
    translated_df.to_csv(output_csv_path, index=False)
    print(f"Translated CSV saved to: {output_csv_path}")