"""
Multi-Model Compatible Video Classification Training Script with Early Stopping

This script provides a complete training pipeline for video classification models,
supporting multiple architectures including:
- 3D CNN (R2+1D)
- Two-Stream Networks (ResNet50 + R2+1D)
- CNN+RNN (ResNet50 + LSTM/GRU)

Features:
- Resume training from checkpoints
- Early stopping to prevent overfitting
- Automatic best model saving
- Training logs and confusion matrix visualization
- Support for multiple model architectures

Author: Zhou Weichen
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision.transforms.functional import normalize
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns
import pandas as pd
import argparse

# Import project modules
import config
from dataset import PreprocessedViscosityDataset
from models import get_model


# --- 1. Helper Functions ---
def parse_args():
    """
    Parse command line arguments for training configuration.

    Returns:
        argparse.Namespace: Parsed arguments containing resume flag and
                           early stopping patience.
    """
    parser = argparse.ArgumentParser(
        description="Multi-model compatible video classification training script"
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume training from the latest checkpoint (latest_checkpoint.pth)'
    )
    parser.add_argument(
        '--early-stopping-patience',
        type=int,
        default=10,
        help='Number of epochs with no improvement after which training will be stopped (default: 10)'
    )
    return parser.parse_args()


def save_checkpoint(state, is_best, output_dir):
    """
    Save model checkpoint.

    This function performs two types of saves:
    1. Always saves a file named 'latest_checkpoint.pth' containing all states
       (model, optimizer, scheduler, etc.) for resuming training at any time.
    2. If current model achieves best performance on validation set (is_best=True),
       saves an additional "best model".

    Args:
        state (dict): Dictionary containing all states to save.
        is_best (bool): Whether the current model is the best so far.
        output_dir (str): Target directory for saving files.
    """
    # Always save latest checkpoint for resume capability
    latest_path = os.path.join(output_dir, "latest_checkpoint.pth")
    torch.save(state, latest_path)

    # If this is the best model, perform additional save
    if is_best:
        # Save model's state_dict
        best_path_file = os.path.join(output_dir, "best_model.pth")
        torch.save(state['model'], best_path_file)
        print(f"Validation accuracy improved. Best model saved to '{best_path_file}'")


def plot_confusion_matrix(true_labels, pred_labels, class_names, output_dir):
    """
    Calculate, plot, and save confusion matrix for the final epoch.

    Args:
        true_labels (list): Ground truth labels.
        pred_labels (list): Predicted labels.
        class_names (list): List of class names.
        output_dir (str): Directory to save the confusion matrix image.
    """
    cm = confusion_matrix(true_labels, pred_labels)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Final Epoch Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    save_path = os.path.join(output_dir, 'confusion_matrix_final.png')
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to '{save_path}'")


# --- 2. Core Training and Evaluation Functions ---

def train_model(model, loader, criterion, optimizer, epoch, hyperparams, scheduler=None):
    """
    Execute one complete training epoch.

    Args:
        model: The neural network model.
        loader: Training data loader.
        criterion: Loss function.
        optimizer: Optimizer.
        epoch (int): Current epoch number.
        hyperparams (dict): Hyperparameter configuration.
        scheduler: Learning rate scheduler (optional).

    Returns:
        tuple: (epoch_loss, epoch_accuracy)
    """
    model.train()  # Set model to training mode
    running_loss, correct_predictions, total_samples = 0.0, 0, 0
    progress_bar = tqdm(loader, desc=f"Epoch {epoch+1}/{hyperparams['epochs']} [Training]")

    for (inputs, labels) in progress_bar:
        optimizer.zero_grad()

        # --- Process data based on model type ---
        if config.MODEL_TYPE == 'twostream':
            rgb, flow = inputs
            rgb = rgb.to(config.DEVICE, non_blocking=True).float().div(255.0)
            flow = flow.to(config.DEVICE, non_blocking=True).float()
            model_input = (rgb, flow)
        else:  # '3dcnn' or 'cnn_rnn'
            model_input = inputs.to(config.DEVICE, non_blocking=True).float().div(255.0)

        labels = labels.to(config.DEVICE, non_blocking=True)

        # Forward pass and compute loss
        outputs = model(model_input)
        loss = criterion(outputs, labels)
        logits = outputs

        loss.backward()
        optimizer.step()

        # Accumulate statistics
        running_loss += loss.item() * labels.size(0)
        _, preds = torch.max(logits, 1)
        correct_predictions += torch.sum(preds == labels.data).item()
        total_samples += labels.size(0)

        # Update tqdm progress bar postfix information
        current_acc = correct_predictions / total_samples
        lr = scheduler.get_last_lr()[0] if scheduler else hyperparams['learning_rate']
        progress_bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{current_acc:.4f}",
                                lr=f"{lr:.1e}")

    epoch_loss = running_loss / total_samples
    epoch_acc = correct_predictions / total_samples
    print(f"Epoch {epoch+1} Training -> Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.4f}")
    return epoch_loss, epoch_acc


def evaluate_model(model, loader, epoch, hyperparams, class_names, output_dir):
    """
    Evaluate model performance on validation set.

    Args:
        model: The neural network model.
        loader: Validation data loader.
        epoch (int): Current epoch number.
        hyperparams (dict): Hyperparameter configuration.
        class_names (list): List of class names.
        output_dir (str): Output directory for saving results.

    Returns:
        float: Validation accuracy.
    """
    model.eval()  # Set model to evaluation mode
    all_preds, all_labels = [], []
    with torch.no_grad():  # Disable gradient computation during evaluation
        progress_bar = tqdm(loader, desc=f"Epoch {epoch+1}/{hyperparams['epochs']} [Evaluating]")
        for inputs, labels in progress_bar:

            # --- Process data based on model type ---
            if config.MODEL_TYPE == 'twostream':
                rgb, flow = inputs
                rgb = rgb.to(config.DEVICE, non_blocking=True).float().div(255.0)
                flow = flow.to(config.DEVICE, non_blocking=True).float()
                model_input = (rgb, flow)
            else:  # '3dcnn' or 'cnn_rnn'
                model_input = inputs.to(config.DEVICE, non_blocking=True).float().div(255.0)

            outputs = model(model_input)
            logits = outputs

            _, preds = torch.max(logits, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    print(f"Epoch {epoch+1} Validation -> Accuracy: {acc:.4f}")

    # Only plot and save final confusion matrix at the end of last epoch
    if (epoch + 1) == hyperparams['epochs']:
        plot_confusion_matrix(all_labels, all_preds, class_names, output_dir)

    return acc


# --- 3. Main Execution Function ---

def main(args):
    """
    Main function that coordinates the entire training pipeline.

    Args:
        args: Command line arguments containing resume flag and early stopping patience.
    """
    print(f"--- Starting Training Pipeline, Current Model Type: {config.MODEL_TYPE} ---")
    print(f"--- All outputs will be saved in: {config.OUTPUT_SAVE_PATH} ---")

    # --- 1. Select configuration based on model type ---
    if config.MODEL_TYPE == 'cnn_rnn':
        hyperparams = config.CNN_RNN_CONFIG
    else:
        hyperparams = config.CNN_CONFIG

    # Add early stopping configuration
    hyperparams['early_stopping_patience'] = args.early_stopping_patience
    print(f"--- Early stopping enabled with patience: {hyperparams['early_stopping_patience']} epochs ---")

    output_dir = config.OUTPUT_SAVE_PATH
    os.makedirs(output_dir, exist_ok=True)

    # --- 2. Prepare datasets and data loaders ---
    train_data_dir = os.path.join(config.PREPROCESSED_DATA_DIR, 'train')
    val_data_dir = os.path.join(config.PREPROCESSED_DATA_DIR, 'val')

    train_dataset = PreprocessedViscosityDataset(data_dir=train_data_dir,
                                                 model_type=config.MODEL_TYPE)
    val_dataset = PreprocessedViscosityDataset(data_dir=val_data_dir,
                                               model_type=config.MODEL_TYPE)

    train_loader = DataLoader(train_dataset, batch_size=hyperparams['batch_size'],
                              shuffle=True, num_workers=config.NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=hyperparams['batch_size'],
                           shuffle=False, num_workers=config.NUM_WORKERS)

    # --- 3. Initialize model, optimizer, loss function, and learning rate scheduler ---
    model = get_model(config.NUM_CLASSES)
    model.to(config.DEVICE)

    criterion = nn.CrossEntropyLoss()

    # Initialize optimizer and scheduler
    print("--- Initializing optimizer... ---")
    optimizer = Adam(model.parameters(), lr=hyperparams['learning_rate'])
    print(f"Optimizer created: {optimizer}")
    print("--- Initializing ReduceLROnPlateau scheduler... ---")
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=3)
    print("Scheduler initialized successfully.")

    # --- 4. Resume training and early stopping variable initialization ---
    start_epoch = 0
    best_val_acc = 0.0
    epochs_no_improve = 0  # Initialize early stopping counter
    checkpoint_path = os.path.join(output_dir, "latest_checkpoint.pth")

    if args.resume and os.path.exists(checkpoint_path):
        print(f"Checkpoint found, resuming training from '{checkpoint_path}'...")
        checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)

        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        # Only load scheduler state if it exists in checkpoint
        if 'scheduler' in checkpoint and scheduler:
            scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint.get('best_val_acc', 0.0)
        # Restore early stopping counter from checkpoint
        epochs_no_improve = checkpoint.get('epochs_no_improve', 0)

        print(f"Resume successful. Will continue training from Epoch {start_epoch + 1}.")
        print(f"Historical best validation accuracy: {best_val_acc:.4f}")
        print(f"Already {epochs_no_improve} consecutive epochs without improvement.")
    else:
        if args.resume:
            print(f"--resume flag provided, but checkpoint '{checkpoint_path}' not found. Starting new training.")
        else:
            print("Starting a completely new training session.")

    # --- 5. Training Loop ---
    for epoch in range(start_epoch, hyperparams['epochs']):
        # Execute training
        train_loss, train_acc = train_model(model, train_loader, criterion, optimizer,
                                           epoch, hyperparams, scheduler)

        # Execute evaluation
        class_names = list(val_dataset.class_to_idx.keys())
        val_acc = evaluate_model(model, val_loader, epoch, hyperparams, class_names,
                                output_dir)

        # Scheduler updates after each epoch based on validation accuracy
        scheduler.step(val_acc)

        # Check if current model is best and update early stopping counter
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            epochs_no_improve = 0  # Reset counter
        else:
            epochs_no_improve += 1
            print(f"Validation accuracy did not improve. Early stopping count: "
                  f"{epochs_no_improve}/{hyperparams['early_stopping_patience']}")

        # Prepare state dictionary to save
        state_to_save = {
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict() if scheduler else None,
            'best_val_acc': best_val_acc,
            'epochs_no_improve': epochs_no_improve  # Save early stopping counter state
        }
        save_checkpoint(state_to_save, is_best, output_dir)

        # Log to CSV file
        log_df = pd.DataFrame([[epoch + 1, train_loss, train_acc, val_acc]])
        log_path = os.path.join(output_dir, 'training_log.csv')
        log_df.to_csv(log_path, mode='a', header=not os.path.exists(log_path),
                     index=False)

        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Check if early stopping is triggered
        if epochs_no_improve >= hyperparams['early_stopping_patience']:
            print(f"\nEarly stopping triggered! Validation accuracy has not improved for "
                  f"{epochs_no_improve} consecutive epochs.")
            print(f"Training stopped early at Epoch {epoch + 1}.")
            break  # Exit training loop

    print(f"\n--- Training Complete ---")
    print(f"Best validation accuracy achieved: {best_val_acc:.4f}")
    print(f"Training log saved to '{os.path.join(output_dir, 'training_log.csv')}'")
    print(f"Best model saved in '{output_dir}' directory.")


if __name__ == '__main__':
    # Parse command line arguments
    cmd_args = parse_args()
    # Execute main function
    main(cmd_args)
