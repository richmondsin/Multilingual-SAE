import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
import csv
import matplotlib.pyplot as plt
from transformers import get_scheduler
import math
from peft import LoraConfig, TaskType, get_peft_model, PeftModel

# Specify the target layer number
target_layer = 20  # Replace this with the desired target layer number

# Path to file in which translated neuronpedia data is stored
csv_path = f'./calculated_output_layer_{target_layer}_base_4k.csv'  # Adjust the path as needed
df = pd.read_csv(csv_path)

# Filter the dataframe for the target layer
target_layer_df = df[df['Layer Number'] == target_layer]

# Retain only rows where all translations are not null or empty
columns_to_check = [f"phraseWindow_{lang}" for lang in ["en", "ml"]]

# Check for valid translations using DataFrame.map
valid_rows = target_layer_df[columns_to_check].apply(lambda row: row.map(lambda x: isinstance(x, str) and x.strip() != "").all(), axis=1)

# Filter only valid rows
filtered_df = target_layer_df[valid_rows]

# Group by 'Index Number' and pick the first valid sequence for each index
filtered_df = filtered_df.groupby('Index Number').first().reset_index()

# Preprocessing the data and saving it to a new CSV file
training_data = []

# Iterate through the filtered DataFrame to prepare the training data
for idx, row in filtered_df.iterrows():
    if idx % 1000 == 0:
        print(f'Loading {idx}th training example')

    layer_num = row["Layer Number"]
    index_num = row["Index Number"]
    english_activation = row["original_MaxValue_en"]
    ml_activation = row["MaxValue_ml"]
    english_sentence = row["phraseWindow_en"]
    translations = [row[f"phraseWindow_{lang}"] for lang in ["ml"]]

    # Store the layer, sentence in English, and sentence in other languages
    training_data.append((layer_num, index_num, english_activation, ml_activation, english_sentence, translations))

# Save the training_data to a CSV file
output_csv_path = f'./training_data_output_layer_{target_layer}_base_4k.csv'

with open(output_csv_path, mode="w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    # Write the header
    writer.writerow(["Layer Number", "Index Number", "English Activation", "Malayalam Activation", "English Sentence", "Translations"])
    # Write each row in training_data
    for layer_num, index_num, english_activation, ml_activation, english_sentence, translations in training_data:
        writer.writerow([layer_num, index_num, english_activation, ml_activation, english_sentence, "|".join(translations)])

print(f"Training data saved to {output_csv_path}")

# Path to the saved CSV file
input_csv_path = f'./training_data_output_layer_{target_layer}_base_4k.csv'

# Initialize an empty list for tokenized training data
tokenized_training_data_initial = []

# Read the CSV file
with open(input_csv_path, mode="r", encoding="utf-8") as file:
    reader = csv.reader(file)
    # Skip the header
    next(reader)
    for row in reader:
        layer_num = int(row[0])  # Layer number
        index_num = int(row[1]) # Index number
        english_activation = float(row[2]) # English activation
        ml_activation = float(row[3]) # Malayalam activation
        english_sentence = row[4]  # English sentence
        translations = row[5].split("|")  # Translations (split by "|")
        tokenized_training_data_initial.append((layer_num, index_num, english_activation, ml_activation, english_sentence, translations))

print(f"Loaded {len(tokenized_training_data_initial)} training samples.")

# Tokenize the training data
model_path = './models--google--gemma-2-2b/snapshots/c5ebcd40d208330abc697524c919956e692655cf'
tokenizer = AutoTokenizer.from_pretrained(model_path)

tokenized_training_data = []
device = torch.device('cuda:2')

affected_indices = set()  # Track affected indices

for i, data in enumerate(tokenized_training_data_initial):
    try:
        layer_num = data[0]
        index_num = data[1]
        english_activation = data[2]
        ml_activation = data[3]

        # Check and encode English sentence
        if data[4] and str(data[4]).strip():  # Ensure it's non-empty
            input_t_en = tokenizer.encode(data[4], return_tensors="pt", add_special_tokens=False).to(device)
            if input_t_en.size(1) == 0:  # Ensure the tensor isn't empty
                raise ValueError("English sentence tokenized to an empty tensor.")
        else:
            print(f"Skipping invalid English sentence at index {i}: {data[4]}")
            affected_indices.add(i)  # Add to affected indices
            continue

        # Check and encode translations
        translated_array = []
        for j, trans in enumerate(data[5]):
            if trans and str(trans).strip():  # Ensure it's non-empty
                encoded_trans = tokenizer.encode(trans, return_tensors="pt", add_special_tokens=False).to(device)
                if encoded_trans.size(1) == 0:  # Ensure the tensor isn't empty
                    raise ValueError(f"Translation {j} tokenized to an empty tensor.")
                translated_array.append(encoded_trans)
            else:
                print(f"Skipping empty or invalid translation {j} at index {i}: {trans}")
                affected_indices.add(i)  # Add to affected indices

        # # Ensure translations are not empty
        # if not translated_array or len(translated_array) < 9:
        #     print(f"Skipping row with missing or empty translations at index {i}")
        #     affected_indices.add(i)  # Add to affected indices
        #     continue

        # Append properly tokenized data
        tokenized_training_data.append((layer_num, index_num, english_activation, ml_activation, input_t_en, translated_array))

    except Exception as e:
        print(f"Error processing row {i}: {e}")
        affected_indices.add(i)  # Add to affected indices

print(f"Total affected indices: {len(affected_indices)}")

# Function to load parameters
def load_parameters(layer, device):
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
    pt_params = {k: torch.from_numpy(v).to(device) for k, v in params.items()}
    return params, pt_params

# Define the Sparse Autoencoder class
class JumpReLUSAE(nn.Module):
    def __init__(self, d_model, d_sae):
        super().__init__()
        self.W_enc = nn.Parameter(torch.zeros(d_model, d_sae))
        self.W_dec = nn.Parameter(torch.zeros(d_sae, d_model))
        self.threshold = nn.Parameter(torch.zeros(d_sae))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.b_dec = nn.Parameter(torch.zeros(d_model))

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

def gather_residual_activations_lora(model, target_layer, inputs):
    target_act = None
    def gather_target_act_hook(mod, inputs, outputs):
        nonlocal target_act
        target_act = outputs[0]
        return outputs
    handle = model.base_model.model.model.layers[target_layer].register_forward_hook(gather_target_act_hook)
    _ = model.forward(inputs)
    handle.remove()
    return target_act

def find_all_linear_names(model):
    linear_names = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            linear_names.append(name)
    return linear_names

# Initialize model and tokenizer
model_path = './models--google--gemma-2-2b/snapshots/c5ebcd40d208330abc697524c919956e692655cf'
model_g = AutoModelForCausalLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Enable gradient checkpointing for memory efficiency
model_g.gradient_checkpointing_enable()

# Define LoRA Configuration
target_modules = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']

# Generate a list of layer indices to transform (e.g., [0, 1, 2, ..., 20])
layers_to_transform = list(range(target_layer + 1))

# LoRA configuration with layers to transform
lora_config = LoraConfig(
    r=64,
    lora_alpha=32,
    target_modules=target_modules,
    lora_dropout=0.05,
    task_type=TaskType.CAUSAL_LM,
    bias="none",
    layers_to_transform=layers_to_transform  # Specify layers up to target_layer
)

# Wrap-up the model with LoRA configurations
lora_model = get_peft_model(model_g, lora_config)

# Optional: Print all linear layers for debugging
linear_names = find_all_linear_names(lora_model)
print(f"Total linear layers: {len(linear_names)}")

# Verify that LoRA is only applied to the specified layers
print("\nLoRA applied to the following layers:")
for name, module in lora_model.named_modules():
    if any(sub in name for sub in target_modules) and "lora" in name:
        print(f"LoRA Layer: {name}")

def plot_loss(loss_history):
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history, marker='o', linestyle='-', color='b')
    plt.title('Training Loss Over Iterations')
    plt.xlabel('No. of Training Data')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.show()

def compute_loss(max_act_t, max_act_t_en, english_activation, ml_activation, alpha=0.25, beta=0.1):
    """
    Computes the loss using the formula:
    f(u, v) = |u - v| + α * ||u - english_activation||² + β * ||v - ml_activation||²

    Args:
        max_act_t: Calculated max activation for Malayalam.
        max_act_t_en: Calculated max activation for English.
        english_activation: Original max activation for English.
        ml_activation: Original max activation for Malayalam.
        alpha: Regularization strength for the English L2 term.
        beta: Regularization strength for the Malayalam L2 term.
    Returns:
        Total loss value.
    """
    # Compute |u - v|
    abs_diff = torch.abs(max_act_t_en - max_act_t)

    # Regularization term to "freeze" English activation
    l2_regularization_en = (max_act_t_en - english_activation) ** 2

    # Regularization term to "freeze" Malayalam activation
    l2_regularization_ml = (max_act_t - ml_activation) ** 2

    # Total loss with both L2 regularizations
    total_loss = abs_diff + alpha * l2_regularization_en + beta * l2_regularization_ml

    # Logging loss contributions for debugging (optional)
    print(f"Absolute Difference (|u - v|): {abs_diff.item():.4f}")
    print(f"L2 Regularization (English): {l2_regularization_en.item():.4f}")
    print(f"L2 Regularization (Malayalam): {l2_regularization_ml.item():.4f}")
    print(f"Total Loss: {total_loss.item():.4f}")

    return total_loss

def create_batches(data, batch_size):
    return [data[i:i + batch_size] for i in range(0, len(data), batch_size)]

gpu_num = 7

def fine_tune_gemma(
        model, 
        training_data, 
        device, 
        batch_size,
        num_of_iters, 
        lr=1e-5, 
        weight_decay=1e-3,
        save_path=f"./models/finetuned_gemma_output_layer_{target_layer}_4k_lora_checkpoint_{gpu_num}"
    ):
    
    print("Fine tuning starts")

    # AdamW optimizer with weight decay
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)

    # Learning rate scheduler
    total_steps = math.ceil(len(training_data) / batch_size) * num_of_iters
    scheduler = get_scheduler(
        "linear", optimizer=optimizer, num_warmup_steps=int(0.05 * total_steps), num_training_steps=total_steps
    )

    params, pt_params = load_parameters(target_layer, device)
    sae = JumpReLUSAE(params['W_enc'].shape[0], params['W_enc'].shape[1])
    sae.load_state_dict(pt_params)
    sae.to(device, dtype=torch.bfloat16)
    model.to(device, dtype=torch.bfloat16)

    print(f"Starting Epoch") 

    # Split data into mini-batches
    batches = create_batches(training_data, batch_size)

    loss_history = []
    for t in range(num_of_iters):
        print(f'{t}\'th iteration')
        for batch in tqdm(batches, desc=f"Epoch {t}"):
            total_loss = torch.zeros((), device=device)
            
            for text in batch:
                index_num = text[1]
                english_activation = torch.tensor(text[2], device=device, dtype=torch.bfloat16) if isinstance(text[2], float) else text[2].to(device, dtype=torch.bfloat16)
                ml_activation = torch.tensor(text[3], device=device, dtype=torch.bfloat16) if isinstance(text[3], float) else text[3].to(device, dtype=torch.bfloat16)
                input_t_en = text[4].to(device)
                act_t_en = gather_residual_activations_lora(model, target_layer, input_t_en)
                sae_acts_t_en = sae.encode(act_t_en.to(torch.bfloat16))
                activation_value_en = sae_acts_t_en[0, :, index_num]
                max_act_t_en = activation_value_en.max()

                # Log specific index activation for English
                print(f"English Activation - Layer {target_layer}, Index {index_num}: {max_act_t_en:.4f}")
            
                for i in range(len(text[5])):
                    input_t = text[5][i].to(device)
                    act_t = gather_residual_activations_lora(model, target_layer, input_t)
                    sae_acts_t = sae.encode(act_t.to(torch.bfloat16))
                    activation_value = sae_acts_t[0, :, index_num]
                    max_act_t = activation_value.max()

                    # Log specific index activation for the translation
                    print(f"Malayalam Activation - Layer {target_layer}, Index {index_num}: {max_act_t:.4f}")
                    
                    # Compute loss
                    layer_loss = compute_loss(max_act_t, max_act_t_en, english_activation, ml_activation)
                    total_loss += layer_loss

            total_loss /= batch_size  # Normalize by batch size and number of translations
            loss_history.append(total_loss.item())

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            scheduler.step() # Update the learning rate dynamically

            # Log current learning rate
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Learning Rate: {current_lr:.6f}, Loss for batch: {total_loss.item()}")

    print("Fine tuning done!")
    print("Saving the model...")
    model.save_pretrained(save_path, safe_serialization=True)
    print(f"Model saved to {save_path}")
    return loss_history


def main():
    device_num = 2

    device = torch.device(f'cuda:{device_num}')

    saved_losses = fine_tune_gemma(
        model=lora_model, 
        training_data=tokenized_training_data, 
        device=device,
        batch_size=4,  # Mini-batch size
        num_of_iters=2, 
        lr=1e-3, 
        weight_decay=1e-5,  # Regularization
    )

    save_dir = f"./models/finetuned_gemma_output_layer_{target_layer}_4k_{gpu_num}"

    base_model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b",
        low_cpu_mem_usage=True,
        return_dict=True,
        torch_dtype=torch.float16,
        device_map={"": device_num}, 
    )

    lora_model_path = f"./models/finetuned_gemma_output_layer_{target_layer}_4k_lora_checkpoint_{gpu_num}"

    peft_model = PeftModel.from_pretrained(base_model, lora_model_path)
    merged_model_lora = peft_model.merge_and_unload()
    merged_model_lora.save_pretrained(save_dir, safe_serialization=True)
    tokenizer.save_pretrained(save_dir)

    print(f"Merged model and tokenizer saved to: {save_dir}")

    plot_loss(saved_losses)


if __name__ == "__main__":
    main()