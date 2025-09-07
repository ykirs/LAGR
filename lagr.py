#!/usr/bin/env python
# -*- coding: utf-8 -*-


import os
import torch
import logging
import argparse
import datetime
from typing import Optional, List, Dict, Any, Tuple, Literal
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaTokenizer
from torch.utils.data import DataLoader

from lib.model_residual import GatedResidualModel, setup_logger
from lib.evaluate_lm import evaluate_model
from lib.data import get_calibration_dataloader

logger = logging.getLogger(__name__)

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Model pruning with adaptive gated residual")
    
    # Model and data parameters
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-2-7b-hf", 
                       help="Model name or path")
    parser.add_argument("--dataset", type=str, default="wikitext2", 
                       help="Calibration dataset name")
    parser.add_argument("--seq_len", type=int, default=512, 
                       help="Maximum sequence length")
    parser.add_argument("--batch_size", type=int, default=2, 
                       help="Batch size")
    parser.add_argument("--num_samples", type=int, default=256, 
                       help="Number of samples for calibration")
    parser.add_argument("--padding", type=str, default="max_length", 
                       help="Padding strategy")
    
    # Pruning parameters
    parser.add_argument("--layers_to_prune", type=str, default=None, 
                       help="Layer indices to prune, comma-separated, e.g., '3,7,11'")
    parser.add_argument("--num_prune_layers", type=int, default=7, 
                       help="Number of layers to prune when auto-selecting")
    parser.add_argument("--auto_select", action="store_true", 
                       help="Whether to automatically select layers to prune")
    parser.add_argument("--angular", action="store_true", 
                       help="Whether to use angular distance for layer importance computation")
    
    # Training parameters
    parser.add_argument("--num_epochs", type=int, default=200, 
                       help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=3e-3, 
                       help="Learning rate")

    # Other parameters
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], 
                       help="Computing device")
    parser.add_argument("--output_dir", type=str, default="./outputs", 
                       help="Output directory")
    parser.add_argument("--log_dir", type=str, default="./logs", 
                       help="Log directory")
    parser.add_argument("--remove_layers", action="store_true", default=True, 
                       help="Whether to remove pruned layers when saving model")
    
    # Evaluation parameters
    parser.add_argument("--evaluate", action="store_true", 
                       help="Whether to perform evaluation")
    parser.add_argument("--eval_ppl", type=str, default="wikitext2,ptb", 
                       help="Datasets for perplexity evaluation, comma-separated")
    parser.add_argument("--eval_tasks", type=str, default="boolq,arc_challenge,winogrande,openbookqa,mathqa", 
                       help="Evaluation tasks, comma-separated")
    parser.add_argument("--num_fewshot", type=int, default=0, 
                       help="Number of few-shot examples")
    parser.add_argument("--limit", type=int, default=-1, 
                       help="Limit number of evaluation samples for debugging")
    
    return parser.parse_args()

def main():
    """Main function"""
    args = parse_args()
    
    # Create output and log directories
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # Setup logging
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = args.model_name.split("/")[-1]
    log_file = os.path.join(args.log_dir, f"lagr_{model_name}_{args.dataset}_num_sample{args.num_samples}_seqlen{args.seq_len}_{timestamp}.log")
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    
    # Clear existing handlers
    if root_logger.hasHandlers():
        root_logger.handlers.clear()
    
    # Add console handler
    console_handler = logging.StreamHandler()
    console_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)
    
    # Add file handler
    file_handler = logging.FileHandler(log_file)
    file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    root_logger.addHandler(file_handler)
    
    # Log parameters
    logger.info(f"Arguments: {args}")
    
    # Load model and tokenizer
    logger.info(f"Loading model {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(args.model_name)
    model = model.to(args.device)
    
    if args.model_name == "jeffwan/llama-7b-hf":
        tokenizer = LlamaTokenizer.from_pretrained(args.model_name, device_map="cpu", trust_remote_code=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # Ensure tokenizer has pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Prepare calibration dataloader
    calibration_dataloader = get_calibration_dataloader(
        dataset_name=args.dataset,
        tokenizer=tokenizer,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        padding=args.padding 
    )
    
    # Create GatedResidualModel instance
    gated_model = GatedResidualModel(model)
    
    # Determine layers to prune
    if args.auto_select:
        logger.info(f"Automatically selecting layers to prune, count: {args.num_prune_layers}")
        calibration_dataloader_compute_bi = get_calibration_dataloader(
            dataset_name=args.dataset,
            tokenizer=tokenizer,
        )
        layer_importances, layers_to_prune = gated_model.compute_bi(
            num_prune_layers=args.num_prune_layers,
            calibration_dataloader=calibration_dataloader_compute_bi,
            angular=args.angular,
            device=args.device,
            log_file=log_file
        )
        logger.info(f"Layer importances: {layer_importances}")
        logger.info(f"Auto-selected pruning layers: {layers_to_prune}")
    else:
        if args.layers_to_prune is None:
            raise ValueError("Please specify layer indices to prune or use auto-selection")
        layers_to_prune = [int(layer) for layer in args.layers_to_prune.split(",")]
        logger.info(f"Specified pruning layers: {layers_to_prune}")
    
    # Apply gated residual connections
    gated_model.apply_gated_residual(
        layers_to_prune=layers_to_prune,
        device=args.device,
        log_file=log_file,
        remove_layers=args.remove_layers
    )
    
    # Train gated residual parameters
    gated_model.train_gated_residual(
        calibration_dataloader=calibration_dataloader,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        device=args.device,
        log_file=log_file
    )
    
    # Print trained gate values
    gate_values = gated_model.print_gate_values(log_file=log_file)
    logger.info(f"Trained gate values: {gate_values}")
    
    logger.info("Model structure:")
    logger.info(gated_model)

    # Save model
    save_dir = os.path.join(args.output_dir, f"lagr_{model_name}_{args.dataset}_num_sample{args.num_samples}_seqlen{args.seq_len}_{timestamp}")
    gated_model.save_model(
        save_dir=save_dir, 
        model_name=f"{model_name}"
    )
    logger.info(f"Model saved to: {save_dir}")
    
    # Evaluate model
    if args.evaluate:
        logger.info("Starting evaluation of model with gated residuals")
        gated_model.model = gated_model.model.to(args.device)
        eval_results = evaluate_model(
            model=gated_model.model,
            tokenizer=tokenizer,
            model_name=args.model_name,
            tasks=args.eval_tasks,
            eval_ppl=args.eval_ppl,
            num_fewshot=args.num_fewshot,
            limit=args.limit,
            batch_size=args.batch_size,
            device=args.device,
            log_file=log_file
        )
        logger.info(f"Evaluation results: {eval_results}")
    
    return gated_model

if __name__ == "__main__":
    main()