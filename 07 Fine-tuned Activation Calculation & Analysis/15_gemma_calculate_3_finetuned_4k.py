import torch
import pandas as pd
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch.nn as nn
from tqdm import tqdm

def load_parameters(layer, device):
    # Dictionary of parameter file paths for each layer
    layer_file_paths = {
        0: "layer_0/width_16k/average_l0_105/params.npz",
        1: "layer_1/width_16k/average_l0_102/params.npz",
        2: "layer_2/width_16k/average_l0_141/params.npz",
        3: "layer_3/width_16k/average_l0_59/params.npz",
        4: "layer_4/width_16k/average_l0_124/params.npz",
        5: "layer_5/width_16k/average_l0_68/params.npz",
        6: "layer_6/width_16k/average_l0_70/params.npz",
        7: "layer_7/width_16k/average_l0_69/params.npz",
        8: "layer_8/width_16k/average_l0_71/params.npz",
        9: "layer_9/width_16k/average_l0_73/params.npz",
        10: "layer_10/width_16k/average_l0_77/params.npz",
        11: "layer_11/width_16k/average_l0_80/params.npz",
        12: "layer_12/width_16k/average_l0_82/params.npz",
        13: "layer_13/width_16k/average_l0_84/params.npz",
        14: "layer_14/width_16k/average_l0_84/params.npz",
        15: "layer_15/width_16k/average_l0_78/params.npz",
        16: "layer_16/width_16k/average_l0_78/params.npz",
        17: "layer_17/width_16k/average_l0_77/params.npz",
        18: "layer_18/width_16k/average_l0_74/params.npz",
        19: "layer_19/width_16k/average_l0_73/params.npz",
        20: "layer_20/width_16k/average_l0_71/params.npz",
        21: "layer_21/width_16k/average_l0_70/params.npz",
        22: "layer_22/width_16k/average_l0_72/params.npz",
        23: "layer_23/width_16k/average_l0_75/params.npz",
        24: "layer_24/width_16k/average_l0_73/params.npz",
        25: "layer_25/width_16k/average_l0_116/params.npz"
    }
    param_file_path = f'./models--google--gemma-scope-2b-pt-res/snapshots/389d928eac6488b7052718d8ea03bf00357bcc63/{layer_file_paths[layer]}'
    params = np.load(param_file_path)
    return {k: torch.from_numpy(v).to(device) for k, v in params.items()}

def gather_residual_activations(model, target_layer, inputs):
    target_act = None
    def gather_target_act_hook(mod, inputs, outputs):
        nonlocal target_act
        target_act = outputs[0].to(torch.float16)
        return outputs

    handle = model.model.layers[target_layer].register_forward_hook(gather_target_act_hook)
    _ = model.forward(inputs)
    handle.remove()
    return target_act

class JumpReLUSAE(nn.Module):
    def __init__(self, d_model, d_sae):
        super().__init__()
        self.W_enc = nn.Parameter(torch.zeros(d_model, d_sae, dtype=torch.float16))
        self.W_dec = nn.Parameter(torch.zeros(d_sae, d_model, dtype=torch.float16))
        self.threshold = nn.Parameter(torch.zeros(d_sae, dtype=torch.float16))
        self.b_enc = nn.Parameter(torch.zeros(d_sae, dtype=torch.float16))
        self.b_dec = nn.Parameter(torch.zeros(d_model, dtype=torch.float16))

    def encode(self, input_acts):
        pre_acts = input_acts @ self.W_enc + self.b_enc
        mask = (pre_acts > self.threshold)
        acts = mask * torch.nn.functional.relu(pre_acts)
        return acts

    def decode(self, acts):
        return acts @ self.W_dec + self.b_dec

    def forward(self, acts):
        acts = self.encode(acts)
        recon = self.decode(acts)
        return recon

def main():
    # Load your CSV
    csv_file_path = './clean_translated_output_final.csv'
    df = pd.read_csv(csv_file_path)

    # Set up CUDA and disable gradient computation to save memory
    torch.set_grad_enabled(False)
    device = 'cuda:2'
    print(f"Primary device for loading model: {device}")

    # Load the model from your local path onto the primary device
    target_layer = 21
    gpu_num = 20
    model_path = f"./models/finetuned_gemma_output_layer_{target_layer}_4k_{gpu_num}"
    model = AutoModelForCausalLM.from_pretrained(model_path).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Specify the layer number you want to process
    # Load parameters for the specified layer
    print(f"Loading parameters for Layer {target_layer}...")
    pt_params = load_parameters(target_layer, device)
    print(f"Parameters loaded for Layer {target_layer}")

    # Initialize the SAE model
    sae = JumpReLUSAE(pt_params['W_enc'].shape[0], pt_params['W_enc'].shape[1])
    sae.load_state_dict(pt_params)
    sae = sae.to(device)  # Make sure SAE is on the same device as the model
    print(f"SAE model initialized for Layer {target_layer}")

    # Filter data for the specified layer
    layer_data = df[df['Layer Number'] == target_layer]
    if layer_data.empty:
        print(f"No data found for Layer {target_layer}, skipping...")
        return

    # Filter to only the first 4000 indices
    unique_indices = layer_data['Index Number'].unique()[:4000]
    layer_data = layer_data[layer_data['Index Number'].isin(unique_indices)]
    
    grouped = layer_data.groupby('Index Number')
    print(f"Processing {len(grouped)} unique Indexes (first 4000) for Layer {target_layer}...")

    # Process each language's phrase window
    languages = ['en', 'ml']
    for language in languages:
        print(f"--- Processing language {language} for Layer {target_layer} ---")

        # Iterate over each group (each unique Index) with a progress bar
        for index, group in tqdm(grouped, desc=f"Processing Indexes", total=len(grouped)):
            max_values = []

            for _, row in group.iterrows():
                phrase = row[f'phraseWindow_{language}']
                if not isinstance(phrase, str) or not phrase.strip():
                    continue

                inputs = tokenizer(phrase, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                target_act = gather_residual_activations(model, target_layer, inputs)
                sae_acts = sae.encode(target_act.to(torch.float16))
                activation_value = sae_acts[0, :, index]
                max_value = activation_value.max().item()
                max_values.append(max_value)

            if max_values:
                avg_max_value = np.mean(max_values)
                if len(max_values) == len(group.index):
                    df.loc[group.index, f'MaxValue_{language}'] = max_values
                    df.loc[group.index, f'avgMaxValue_{language}'] = avg_max_value
                # else:
                #     print(f"Length mismatch for Index {index} in Language {language}: {len(max_values)} vs {len(group.index)}")

                print(f"Average activation value for Layer {target_layer}, Language {language}, Index {index}: {avg_max_value}")
            # else:
            #     print(f"No max values collected for Layer {target_layer}, Language {language}, Index {index}")

        # Indicate that the processing for the current language and layer is done
        print(f"Processing for language '{language}' for Layer {target_layer} is complete.")

    # Filter only the data for the current layer
    layer_data_to_save = df[df['Layer Number'] == target_layer]

    # Save only the filtered data for the specified layer
    final_output_file_path = f'./calculated_output_layer_{target_layer}_finetuned_4k_{gpu_num}.csv'
    layer_data_to_save.to_csv(final_output_file_path, index=False)
    print(f"Final progress for Layer {target_layer} saved to: {final_output_file_path}")

if __name__ == "__main__":
    main()