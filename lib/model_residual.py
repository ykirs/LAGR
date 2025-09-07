import torch
import torch.nn as nn
import logging
import os
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Optional, List, Literal, Dict, Union, Tuple, Any

logger = logging.getLogger(__name__)


def setup_logger(log_file=None):
    # Check if file handler already exists
    has_file_handler = any(isinstance(h, logging.FileHandler) for h in logger.handlers)
    has_console_handler = any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers)
    
    # If correct handlers already exist, return directly
    if (log_file is None or has_file_handler) and has_console_handler:
        return logger
    
    # Clear existing handlers
    if logger.hasHandlers():
        logger.handlers.clear()
    
    logger.setLevel(logging.INFO)
    
    # Add console handler
    console_handler = logging.StreamHandler()
    console_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # If log file provided, add file handler
    if log_file:
        # Ensure log directory exists
        log_dir = os.path.dirname(log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            
        file_handler = logging.FileHandler(log_file)
        file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
    
    return logger


class GatedResidual(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(1, 1, hidden_size))

    def forward(self, x: torch.Tensor, residual: Optional[torch.Tensor] = None) -> torch.Tensor:
        if residual is None:
            return x
        gate = torch.sigmoid(self.gate)
        return gate * x + (1 - gate) * residual

    def get_gate_value(self) -> float:
        return torch.sigmoid(self.gate.data.mean()).item()


class GatedResidualWrapper(nn.Module):
    def __init__(
        self, 
        layer: nn.Module, 
        hidden_size: int,
        position: Literal['prev', 'next'],
        residual_storage: Dict[str, torch.Tensor]
    ):
        super().__init__()
        self.layer = layer
        self.position = position
        self.residual_storage = residual_storage
        self.gated_residual = GatedResidual(hidden_size)
    
    def forward(self, hidden_states, *args, **kwargs):
        if self.position == 'prev':
            self.residual_storage['input'] = hidden_states
            
            outputs = self.layer(hidden_states, *args, **kwargs)
            
            if isinstance(outputs, tuple):
                self.residual_storage['output'] = outputs[0]
                result = self.gated_residual(outputs[0], hidden_states)
                return (result,) + outputs[1:]
            else:
                self.residual_storage['output'] = outputs
                return self.gated_residual(outputs, hidden_states)
                
        else:  # position == 'next'
            residual = self.residual_storage.get('output', None)
            outputs = self.layer(hidden_states, *args, **kwargs)
            if residual is not None:
                if isinstance(outputs, tuple):
                    result = self.gated_residual(outputs[0], residual)
                    return (result,) + outputs[1:]
                else:
                    return self.gated_residual(outputs, residual)
            return outputs
    
    def get_gate_value(self) -> float:
        return self.gated_residual.get_gate_value()


class GatedProjectionWrapper(nn.Module):
    def __init__(
        self, 
        proj: nn.Module, 
        hidden_size: int,
        proj_type: Literal['o_proj', 'down_proj', 'other'] = 'other'
    ):
        super().__init__()
        self.proj = proj
        self.proj_type = proj_type
        self.gated_residual = GatedResidual(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        
        output = self.proj(x)
        
        if residual.size(-1) != output.size(-1):
            adapter_name = f"{self.proj_type}_adapter"
            if not hasattr(self, adapter_name):
                in_features = residual.size(-1)
                out_features = output.size(-1)
                adapter = nn.Linear(in_features, out_features).to(output.device)
                if out_features <= in_features and hasattr(nn.init, 'eye_'):
                    nn.init.eye_(adapter.weight[:, :out_features])
                adapter.bias.data.zero_()
                setattr(self, adapter_name, adapter)

            adapter = getattr(self, adapter_name)
            adjusted_residual = adapter(residual)
            return self.gated_residual(output, adjusted_residual)
        return self.gated_residual(output, residual)
    
    def get_gate_value(self) -> float:
        return self.gated_residual.get_gate_value()


class GatedResidualModel(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.gated_residuals = {}
        self.redundant_layers = []
        self._original_forwards = {}
        self.layer_groups = []
        self.residual_storage = {}
        self.gated_projections = {}
        
    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)
    
    def identify_continuous_layers(self, layers: List[int]) -> List[List[int]]:
        if not layers:
            return []
        
        sorted_layers = sorted(layers)
        
        groups = []
        current_group = [sorted_layers[0]]
        
        for i in range(1, len(sorted_layers)):
            if sorted_layers[i] == sorted_layers[i-1] + 1:
                current_group.append(sorted_layers[i])
            else:
                groups.append(current_group)
                current_group = [sorted_layers[i]]
        
        groups.append(current_group)
        
        return groups
        
    def apply_gated_residual(
        self,
        layers_to_prune: List[int],
        device: Literal["cuda", "cpu"] = "cuda",
        log_file: Optional[str] = None,
        remove_layers: bool = True  
    ) -> Dict[int, GatedResidualWrapper]:
        logger.info(f"Start processing pruning layers {layers_to_prune}")
        
        self.redundant_layers = layers_to_prune
        
        num_layers = len(self.model.model.layers)
        valid_layers = [layer for layer in layers_to_prune if 0 <= layer < num_layers]
        if len(valid_layers) != len(layers_to_prune):
            invalid_layers = set(layers_to_prune) - set(valid_layers)
            logger.warning(f"Invalid layer indices will be ignored: {invalid_layers}")
        
        if not valid_layers:
            logger.warning("No valid layer indices, skipping processing")
            return {}

        self.layer_groups = self.identify_continuous_layers(valid_layers)
        logger.info(f"Identified continuous layer groups: {self.layer_groups}")
        
        hidden_size = self.model.config.hidden_size
        
        layer_index_map = {}
        
        if remove_layers:
            logger.info("Remove redundant layers")
            for layer_idx in sorted(valid_layers, reverse=True):
                try:
                    logger.info(f"Remove layer {layer_idx}")
                    del self.model.model.layers[layer_idx]
                except IndexError:
                    logger.warning(f"Cannot remove layer {layer_idx}, it may have been removed")
            
            new_idx = 0
            for original_idx in range(num_layers):
                if original_idx not in valid_layers:
                    layer_index_map[original_idx] = new_idx
                    new_idx += 1
        
        for group in self.layer_groups:
            first_layer = min(group)
            last_layer = max(group)
            
            prev_layer_idx = first_layer - 1
            next_layer_idx = last_layer + 1
            
            if prev_layer_idx < 0 or next_layer_idx >= num_layers:
                logger.warning(f"Group {group} is near the model boundary, cannot add gated residual connections")
                continue
            
            if remove_layers:
                if prev_layer_idx not in layer_index_map or (next_layer_idx not in valid_layers and next_layer_idx not in layer_index_map):
                    logger.warning(f"Group {group} previous and next layer indexes cannot be mapped, skipping")
                    continue
                mapped_prev_layer = layer_index_map[prev_layer_idx]
                while next_layer_idx in valid_layers and next_layer_idx < num_layers:
                    next_layer_idx += 1
                
                if next_layer_idx >= num_layers:
                    logger.warning(f"Group {group} has no non-pruning layer after, skipping")
                    continue
                
                mapped_next_layer = layer_index_map[next_layer_idx]
                
                group_residual_storage = {}
                
                prev_layer = self.model.model.layers[mapped_prev_layer]
                # Add gated projection to o_proj of previous layer
                if hasattr(prev_layer, 'self_attn') and hasattr(prev_layer.self_attn, 'o_proj'):
                    o_proj = prev_layer.self_attn.o_proj
                    o_proj_wrapper = GatedProjectionWrapper(
                        proj=o_proj,
                        hidden_size=hidden_size,
                        proj_type='o_proj'
                    ).to(device)
                    prev_layer.self_attn.o_proj = o_proj_wrapper
                    
                    key = f"layer_{mapped_prev_layer}_o_proj"
                    self.gated_projections[key] = o_proj_wrapper
                    logger.info(f"Added gated projection to o_proj of layer {mapped_prev_layer}")
                
                prev_wrapper = GatedResidualWrapper(
                    layer=prev_layer,
                    hidden_size=hidden_size,
                    position='prev',
                    residual_storage=group_residual_storage
                ).to(device)
                self.model.model.layers[mapped_prev_layer] = prev_wrapper
                
                next_layer = self.model.model.layers[mapped_next_layer]

                # Add gated projection to o_proj of next layer
                if hasattr(next_layer, 'self_attn') and hasattr(next_layer.self_attn, 'o_proj'):
                    o_proj = next_layer.self_attn.o_proj
                    o_proj_wrapper = GatedProjectionWrapper(
                        proj=o_proj,
                        hidden_size=hidden_size,
                        proj_type='o_proj'
                    ).to(device)
                    next_layer.self_attn.o_proj = o_proj_wrapper
                    
                    key = f"layer_{mapped_next_layer}_o_proj"
                    self.gated_projections[key] = o_proj_wrapper
                    logger.info(f"Added gated projection to o_proj of layer {mapped_next_layer}")

                next_wrapper = GatedResidualWrapper(
                    layer=next_layer,
                    hidden_size=hidden_size,
                    position='next',
                    residual_storage=group_residual_storage
                ).to(device)
                self.model.model.layers[mapped_next_layer] = next_wrapper
                
                prev_gate_key = f"prev_{mapped_prev_layer}"
                next_gate_key = f"next_{mapped_next_layer}"
                self.gated_residuals[prev_gate_key] = prev_wrapper
                self.gated_residuals[next_gate_key] = next_wrapper
                
                logger.info(f"Added gated residual connections to group {group}, previous: layer {mapped_prev_layer}, next: layer {mapped_next_layer}")
            else:
                logger.warning("Only support adding gated residual connections when removing layers")
        
        return self.gated_residuals
    
    def apply_gated_projections(
        self,
        layers: List[int],
        device: Literal["cuda", "cpu"] = "cuda",
        log_file: Optional[str] = None
    ) -> Dict[str, GatedProjectionWrapper]:
        setup_logger(log_file)
        logger.info(f"Add gated projections to layers {layers}")
        
        if not self.layer_groups or not self.redundant_layers:
            logger.warning("No pruning layer information, cannot determine previous and next layers")
            return {}
        
        prev_layers = []
        next_layers = []
        
        for group in self.layer_groups:
            first_layer = min(group)
            last_layer = max(group)
            
            prev_layer = first_layer - 1
            next_layer = last_layer + 1
            
            if prev_layer >= 0:
                prev_layers.append(prev_layer)
            
            if next_layer < len(self.model.model.layers) + len(self.redundant_layers):
                next_layers.append(next_layer)
        
        layer_index_map = {}
        new_idx = 0
        num_layers = len(self.model.model.layers) + len(self.redundant_layers)
        for original_idx in range(num_layers):
            if original_idx not in self.redundant_layers:
                layer_index_map[original_idx] = new_idx
                new_idx += 1
        
        target_layers = []
        for layer in prev_layers + next_layers:
            if layer in layer_index_map:
                target_layers.append(layer_index_map[layer])
        
        logger.info(f"o_proj and down_proj gated projections will be added for the following layers: {target_layers}")

        self.gated_projections = {}
        
        hidden_size = self.model.config.hidden_size
        
        for layer_idx in target_layers:
            if layer_idx >= len(self.model.model.layers):
                logger.warning(f"Layer index {layer_idx} out of range, skipping")
                continue
            
            layer = self.model.model.layers[layer_idx]
            
            if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'o_proj'):
                o_proj = layer.self_attn.o_proj
                o_proj_wrapper = GatedProjectionWrapper(
                    proj=o_proj,
                    hidden_size=hidden_size,
                    proj_type='o_proj'
                ).to(device)
                layer.self_attn.o_proj = o_proj_wrapper
                
                key = f"layer_{layer_idx}_o_proj"
                self.gated_projections[key] = o_proj_wrapper
                logger.info(f"Added gated projection to o_proj of layer {layer_idx}")
        
        return self.gated_projections
    
    def train_gated_projections(
        self,
        calibration_dataloader: DataLoader,
        num_epochs: int = 100,
        learning_rate: float = 5e-3,
        weight_decay: float = 0.05,
        device: Literal["cuda", "cpu"] = "cuda",
        log_file: Optional[str] = None,
    ) -> None:
        setup_logger(log_file)
        logger.info(f"Train gated projection parameters, total {len(self.gated_projections)} gated modules")
        
        if not self.gated_projections:
            logger.warning("No gated projection modules, skipping training")
            return
        
        for param in self.model.parameters():
            param.requires_grad = False
        
        parameters = []
        for wrapper in self.gated_projections.values():
            wrapper.gated_residual.gate.requires_grad = True
            parameters.append(wrapper.gated_residual.gate)
            if hasattr(wrapper, 'down_proj_adapter'):
                for param in wrapper.down_proj_adapter.parameters():
                    param.requires_grad = True
                    parameters.append(param)
        
        optimizer = torch.optim.AdamW(
            parameters, 
            lr=learning_rate, 
            weight_decay=weight_decay
        )
        
        self.model.train()
        for epoch in range(num_epochs):
            total_loss = 0.0
            num_batches = 0
            
            for batch in tqdm(calibration_dataloader, desc=f"Train gated projection Epoch {epoch+1}/{num_epochs}"):
                if isinstance(batch, dict):
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch.get("attention_mask", None)
                    if attention_mask is not None:
                        attention_mask = attention_mask.to(device)
                    
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=input_ids,
                        return_dict=True
                    )
                else:
                    inputs = batch[0].to(device)
                    labels = batch[1].to(device) if len(batch) > 1 else inputs

                    outputs = self.model(inputs=inputs, labels=labels, return_dict=True)
                
                loss = outputs.loss
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / num_batches
            logger.info(f"Epoch {epoch+1}/{num_epochs}, average loss: {avg_loss:.4f}")
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                gate_values_str = ", ".join([f"{k}: {v.get_gate_value():.4f}" for k, v in self.gated_projections.items()])
                logger.info(f"Current gate values: {gate_values_str}")
        
        for key, wrapper in self.gated_projections.items():
            gate_value = wrapper.get_gate_value()
            logger.info(f"{key} gate value: {gate_value:.4f}")
        
        self.model.eval()
    
    def train_gated_residual(
        self,
        calibration_dataloader: DataLoader,
        num_epochs: int = 100,
        learning_rate: float = 5e-3,
        weight_decay: float = 0.05,
        warmup_ratio: float = 0.05,
        lr_scheduler_type: Literal["cosine", "linear", "constant"] = "cosine",
        gradient_clip_val: Optional[float] = 1.0,
        early_stopping_patience: Optional[int] = 10,
        early_stopping_threshold: float = 0.0001,
        device: Literal["cuda", "cpu"] = "cuda",
        log_file: Optional[str] = None,
    ) -> None:
        # setup_logger(log_file)
        logger.info(f"Train gated residual parameters, total {len(self.gated_residuals)+len(self.gated_projections)} gated modules")
        
        if not self.gated_residuals:
            logger.warning("No gated residual modules, skipping training")
            return
        if not self.gated_projections:
            logger.warning("No gated projection modules, skipping training")
            return
        
        for param in self.model.parameters():
            param.requires_grad = False
        
        for wrapper in self.gated_residuals.values():
            wrapper.gated_residual.gate.requires_grad = True

        for wrapper in self.gated_projections.values():
            wrapper.gated_residual.gate.requires_grad = True

        parameters = [wrapper.gated_residual.gate for wrapper in self.gated_residuals.values()]
        parameters.extend([wrapper.gated_residual.gate for wrapper in self.gated_projections.values()])
        print(len(parameters))
        optimizer = torch.optim.AdamW(
            parameters, 
            lr=learning_rate, 
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        total_steps = len(calibration_dataloader) * num_epochs
        warmup_steps = int(total_steps * warmup_ratio)
        
        if lr_scheduler_type == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=total_steps - warmup_steps, eta_min=1e-6
            )
        elif lr_scheduler_type == "linear":
            scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer, 
                start_factor=1.0, 
                end_factor=0.01,
                total_iters=total_steps - warmup_steps
            )
        else:  # constant
            scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=total_steps)
        
        if warmup_steps > 0:
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[
                    torch.optim.lr_scheduler.LinearLR(
                        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
                    ),
                    scheduler
                ],
                milestones=[warmup_steps]
            )
        
        best_loss = float('inf')
        no_improve_count = 0
        best_gate_values = {}
        
        self.model.train()
        for epoch in range(num_epochs):
            total_loss = 0.0
            num_batches = 0
            
            for batch in tqdm(calibration_dataloader, desc=f"Train gated residual Epoch {epoch+1}/{num_epochs}"):
                if isinstance(batch, dict):
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch.get("attention_mask", None)
                    if attention_mask is not None:
                        attention_mask = attention_mask.to(device)
                    
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=input_ids,
                        return_dict=True
                    )
                else:
                    inputs = batch[0].to(device)
                    labels = batch[1].to(device) if len(batch) > 1 else inputs

                    outputs = self.model(inputs=inputs, labels=labels, return_dict=True)
                
                loss = outputs.loss
                
                optimizer.zero_grad()
                loss.backward()
                
                if gradient_clip_val is not None:
                    torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_val)
                
                optimizer.step()
                scheduler.step()
                
                current_lr = scheduler.get_last_lr()[0]
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / num_batches
            logger.info(f"Epoch {epoch+1}/{num_epochs}, average loss: {avg_loss:.4f}, learning rate: {current_lr:.6f}")
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                gate_values_str = ", ".join([f"{k}: {v.get_gate_value():.4f}" for k, v in self.gated_residuals.items()])
                logger.info(f"Current gate values: {gate_values_str}")
                gate_values_str = ", ".join([f"{k}: {v.get_gate_value():.4f}" for k, v in self.gated_projections.items()])
                logger.info(f"Current gated projection values: {gate_values_str}")
            
        for layer_idx, wrapper in self.gated_residuals.items():
            gate_value = wrapper.get_gate_value()
            logger.info(f"Layer {layer_idx} gate value: {gate_value:.4f}")
        
        self.model.eval()
    
    def print_gate_values(self, log_file: Optional[str] = None) -> Dict[str, float]:
        setup_logger(log_file)
        gate_values = {}
        
        for key, wrapper in self.gated_residuals.items():
            gate_value = wrapper.get_gate_value()
            gate_values[key] = gate_value
            logger.info(f"Gated residual {key} gate value: {gate_value:.4f}")
        
        return gate_values
    
    def print_projection_gate_values(self, log_file: Optional[str] = None) -> Dict[str, float]:
        setup_logger(log_file)
        gate_values = {}
        
        for key, wrapper in self.gated_projections.items():
            gate_value = wrapper.get_gate_value()
            gate_values[key] = gate_value
            logger.info(f"Gated projection {key} gate value: {gate_value:.4f}")
        
        return gate_values
    
    def save_model(self, save_dir: str, model_name: str = "gated_model") -> str:
        os.makedirs(save_dir, exist_ok=True)
     
        model_path = os.path.join(save_dir, f"{model_name}.pt")
        torch.save(self.model, model_path)
        
        gated_residual_path = os.path.join(save_dir, f"{model_name}_gated_residual.pt")
        gated_residual_state = {
            "redundant_layers": self.redundant_layers,
            "layer_groups": self.layer_groups,
            "projection_gate_params": {
                key: {
                    'proj_type': wrapper.proj_type,
                    'gate': wrapper.gated_residual.state_dict()
                }
                for key, wrapper in self.gated_projections.items()
            }
        }
        torch.save(gated_residual_state, gated_residual_path)
        
        logger.info(f"Model saved to {model_path}")
        logger.info(f"Gated parameters saved to {gated_residual_path}")
        
        return save_dir

    def compute_bi(
        self,
        num_prune_layers: Optional[int] = 1,
        calibration_dataloader: Optional[DataLoader] = None,
        angular: bool = False,
        device: Literal["cpu", "cuda"] = "cuda",
        log_file: Optional[str] = None,
        *args, **kwargs
    ):
        # setup_logger(log_file)
        print("num_prune_layers", num_prune_layers)

        from tools.utils_func import block_influence
        import numpy as np
        
        self.model = self.model.to(device)
        
        layer_importances = [0 for _ in self.model.model.layers]
        
        def compute_bi_hiddens(hiddens: List[torch.Tensor], num_prune_layers: int):
            if not angular:
                num_prune_layers = 1

            for i in range(len(hiddens) - num_prune_layers):
                in_hidden = hiddens[i]
                out_hidden = hiddens[i+num_prune_layers]
                if angular:
                    in_hidden = in_hidden[:,-1:]
                    out_hidden = out_hidden[:,-1:]
                
                layer_importances[i] += block_influence(
                    in_hidden,
                    out_hidden,
                    angular=angular
                ).mean().cpu().item()

        logger.info("=======>Compute layer redundancy")
        assert calibration_dataloader is not None, "Please provide a calibration dataloader to compute layer importance"
        with torch.no_grad():
            for batch in tqdm(calibration_dataloader, desc="Compute redundancy", total=len(calibration_dataloader), leave=True):
                if isinstance(batch, dict):
                    input_ids = batch["input_ids"].to(device=device)
                    attention_mask = batch.get("attention_mask", None)
                    if attention_mask is not None:
                        attention_mask = attention_mask.to(device=device)
                else:
                    attention_mask = None
                    input_ids = batch[0].to(device=device)
                    
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, output_hidden_states=True, return_dict=True)
                hiddens = outputs.hidden_states

                compute_bi_hiddens(hiddens=hiddens, num_prune_layers=num_prune_layers)
                del input_ids, attention_mask, outputs, hiddens
                torch.cuda.empty_cache()
        
        if angular:
            start_layer = np.argsort(np.array(layer_importances[:-num_prune_layers+1]))[0]
            layers_to_remove = list(range(start_layer, start_layer + num_prune_layers))
        else:
            layers_to_remove = np.argsort(np.array(layer_importances))[:num_prune_layers].tolist()
        
        self.redundant_layers = layers_to_remove
        
        return layer_importances, layers_to_remove
    
    def restore_original_forwards(self):
        for layer_idx, original_forward in self._original_forwards.items():
            if layer_idx < len(self.model.model.layers):
                self.model.model.layers[layer_idx].forward = original_forward
        
        self._original_forwards = {}
        self.gated_residuals = {}
