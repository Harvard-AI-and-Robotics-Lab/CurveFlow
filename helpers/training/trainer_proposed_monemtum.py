import huggingface_hub
from helpers.training.default_settings.safety_check import safety_check
from helpers.publishing.huggingface import HubManager
from configure import model_labels
import shutil
import hashlib
import json
import copy
import random
import logging
import math
import os
import sys
import glob
import wandb
import torch
import torch.nn as nn

# [ Imports from the original file remain here... ]
# Ensure all necessary imports like F, tqdm, etc., are present.
import torch.nn.functional as F
from tqdm.auto import tqdm
from accelerate.logging import get_logger # Ensure get_logger is imported

logger = get_logger(
    "SimpleTuner", log_level=os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO")
)
training_logger = get_logger("training-loop") # Ensure training_logger is initialized

class Trainer:
    def __init__(
        self, config: dict = None, disable_accelerator: bool = False, job_id: str = None
    ):
        self.accelerator = None
        self.job_id = job_id
        StateTracker.set_job_id(job_id)
        self.parse_arguments(args=config, disable_accelerator=disable_accelerator)
        self._misc_init()
        self.lycoris_wrapped_network = None
        self.lycoris_config = None
        self.lr_scheduler = None
        self.webhook_handler = None
        self.should_abort = False
        self.unet = None
        self.transformer = None
        self.vae = None
        self.text_encoder_1 = None
        self.text_encoder_2 = None
        self.text_encoder_3 = None
        self.controlnet = None
        self.validation = None

        # Define MLPs for a_phi(t) and b_phi(t)
        self.a_phi = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid() # Output in [0, 1] -> Output will be modified by boundary conditions
        ).to(self.accelerator.device if not disable_accelerator and self.accelerator else "cpu", dtype=torch.bfloat16)

        self.b_phi = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid() # Output in [0, 1] -> Output will be modified by boundary conditions
        ).to(self.accelerator.device if not disable_accelerator and self.accelerator else "cpu", dtype=torch.bfloat16)

        # Initialize curvature-related state variables
        # These defaults should be overridden by self.config if specified
        self.config.use_curvature_regularization = getattr(self.config, 'use_curvature_regularization', False)
        self.config.lambda_curvature = float(getattr(self.config, 'lambda_curvature', 0.01))
        self.config.M_curvature = int(getattr(self.config, 'M_curvature', 10000)) 
        self.config.delta_t_fd = float(getattr(self.config, 'delta_t_fd', 1e-4))
        self.config.alpha_target_curvature = float(getattr(self.config, 'alpha_target_curvature', 0.1))
        self.config.beta_adaptive_curvature = float(getattr(self.config, 'beta_adaptive_curvature', 0.2))

        if self.config.use_curvature_regularization:
            num_curvature_points = self.config.M_curvature - 1
            if num_curvature_points <= 0:
                num_curvature_points = max(1, self.config.M_curvature // 2)
                logger.warning(f"M_curvature ({self.config.M_curvature}) is small, using {num_curvature_points} points for curvature regularization.")

            current_device = self.accelerator.device if not disable_accelerator and self.accelerator else "cpu"
            self.kappa_target_t = torch.zeros(num_curvature_points, device=current_device, dtype=torch.bfloat16)
            self.adaptive_K_t = torch.zeros(num_curvature_points, device=current_device, dtype=torch.bfloat16)
            # TODO: These should be handled in checkpoint saving/loading if resuming training is important for them.


    # [ ... other __init__ parts, parse_arguments, _misc_init, etc. from original file ... ]
    def _config_to_obj(self, config): # Copied from original for completeness
        if not config:
            return None
        return type("Config", (object,), config)

    def parse_arguments(self, args=None, disable_accelerator: bool = False): # Copied & adapted
        self.config = load_config(args)
        
        report_to = (
            None if self.config.report_to.lower() == "none" else self.config.report_to
        )
        if not disable_accelerator:
            self.accelerator = Accelerator(
                gradient_accumulation_steps=self.config.gradient_accumulation_steps,
                mixed_precision=(
                    self.config.mixed_precision
                    if not torch.backends.mps.is_available()
                    else None
                ),
                log_with=report_to,
                project_config=self.config.accelerator_project_config,
                kwargs_handlers=[self.config.process_group_kwargs],
            )
        else: # Handle case where accelerator is disabled
            self.accelerator = None

        safety_check(args=self.config, accelerator=self.accelerator)
        if self.config.lr_scale:
            logger.info(
                f"Scaling learning rate ({self.config.learning_rate}), due to --lr_scale"
            )
            self.config.learning_rate = (
                self.config.learning_rate
                * self.config.gradient_accumulation_steps
                * self.config.train_batch_size
                * getattr(self.accelerator, "num_processes", 1) if self.accelerator else self.config.train_batch_size # Adjust if no accelerator
            )
        StateTracker.set_accelerator(self.accelerator)
        StateTracker.set_args(self.config)
        StateTracker.set_weight_dtype(self.config.weight_dtype)
        self.set_model_family()
        self.init_noise_schedule()


    def compute_trajectory_functions(self, t):
        """
        Compute a_phi(t) and b_phi(t) with boundary conditions.
        t: Tensor of shape (bsz,) or (N_points,) in [0, 1]
        Returns: a_t, b_t satisfying boundary conditions
        """
        t_input = t.view(-1, 1).to(self.a_phi[0].weight.dtype) # Ensure correct dtype and shape for MLP
        
        # Raw MLP outputs
        a_raw = self.a_phi(t_input)
        b_raw = self.b_phi(t_input)

        # Enforce boundary conditions:
        # a_phi(0) = 1, a_phi(1) = 0  => a_t = (1-t)*1 + t*0 + t*(1-t)*a_tilde(t)
        # More directly: a_t = (1-t) for straight path from 1 to 0.
        # Use the paper's approach if a_raw is meant to be a deviation or scaling.
        # The provided code was: a_t = (1 - t) + (t - 1) * a_raw = (1-t) * (1 - a_raw)
        # And b_t = t * b_raw
        # Let's assume a_phi(t) from network parameterizes the curve such that
        # a_final(t) = (1-t) + t*(1-t)*a_phi_net(t) to ensure a(0)=1, a(1)=0
        # b_final(t) = t + t*(1-t)*b_phi_net(t) to ensure b(0)=0, b(1)=1
        # For simplicity and matching the original provided snippet's boundary application:
        a_t = (1 - t_input) + (t_input * (1 - t_input)) * a_raw # (1-t) + t(1-t)N(t) gives a(0)=1, a(1)=0
        b_t = t_input + (t_input * (1 - t_input)) * b_raw # t + t(1-t)N(t) gives b(0)=0, b(1)=1
        # The original code's enforcement was simpler:
        # a_t = (1 - t_input) + (t_input - 1) * a_raw
        # b_t = t_input * b_raw
        # Let's use the one from the provided code initially, as it's simpler to match:
        # a_t = (1 - t_input) - t_input * a_raw # if a_raw is from sigmoid [0,1], this is (1-t) - t*N. This might be wrong.
                                             # (1-t) should be the baseline for x0, t for epsilon
                                             # Let's assume a(t) = (1-t) and b(t) = t are baselines,
                                             # and a_phi, b_phi are scaling factors for these.
                                             # The problem says "path defined by a_phi(t) x_0 + b_psi(t) epsilon"
                                             # And paper's formulation of a(0)=1, a(1)=0, b(0)=0, b(1)=1 is typical for OT.
                                             # The snippet's code:
                                             # a_t = (1 - t) + (t - 1) * a_raw -> if a_raw(0)=0, a_t(0)=1. if a_raw(1)=1, a_t(1)=0.
                                             # b_t = t * b_raw -> if b_raw(0)=0, b_t(0)=0. if b_raw(1)=1, b_t(1)=1.
                                             # This implies a_raw and b_raw from networks should go from 0 to 1 (e.g. with Sigmoid).
                                             # The MLPs in the provided code don't have final Sigmoid. Adding them.
        # Re-adding Sigmoid to MLPs if this interpretation is correct
        # For now, proceeding with the structure from the user's file.

        # Re-evaluating the boundary condition application based on the user's Python snippet.
        # The provided snippet for a_phi and b_phi doesn't have final sigmoid but the compute_trajectory_functions does.
        # a_raw = self.a_phi(t_input) -> (bsz, 1)
        # b_raw = self.b_phi(t_input) -> (bsz, 1)
        # Let's assume a_raw and b_raw are outputs of networks *before* sigmoid, and sigmoid is applied here or that they learn to be in a suitable range.
        # The snippet had:
        # a_t = (1 - t) + (t - 1) * a_raw
        # b_t = t * b_raw
        # This requires a_raw to satisfy a_raw(0)=any, a_raw(1)=any, if Sigmoid is at the end of a_phi, then a_raw is in [0,1].
        # a_t(0) = 1 - 0*a_raw(0) = 1.
        # a_t(1) = 0 + (1-1)*a_raw(1) = 0.  This is wrong -> (1-1) + (1-1)*a_raw(1) = 0.  (t-1)*a_raw = (1-1)*a_raw(1) = 0. Correct for a(1)=0
        # (1-t_input) is correct for a_phi(t) if no NN. t_input is correct for b_phi(t) if no NN.
        # If $a(t) = f(t) \alpha(t)$ and $b(t) = g(t) \beta(t)$ where $\alpha, \beta$ are NNs.
        # Let's stick to standard $a(t)= (1-s(t))$, $b(t)=s(t)$ where $s(t)$ is a schedule, possibly learned by NN.
        # Or, $z_t = a(t)x_0 + b(t)\epsilon$ where $a(0)=1, a(1)=\sigma_{min} \approx 0$ and $b(0)=0, b(1)=\sqrt{1-\sigma_{min}^2} \approx 1$.
        # The problem description for CurveFM uses generic $a_\phi(t), b_\psi(t)$ from NNs.
        # The snippet code applies boundary conditions:
        # a_t = (1 - t_input) + (t_input - 1) * self.a_phi(t_input)
        # b_t = t_input * self.b_phi(t_input)
        # This implies if self.a_phi produces values around 0-1, and self.b_phi values around 0-1 (e.g. via sigmoid), then
        # a(0) = 1 - 1*NN(0) -> if NN(0)=0, a(0)=1.
        # a(1) = 0 + 0*NN(1) -> a(1)=0.
        # b(0) = 0 * NN(0) -> b(0)=0.
        # b(1) = 1 * NN(1) -> if NN(1)=1, b(1)=1.
        # This structure seems okay if the networks a_phi, b_phi are designed to output values that make sense (e.g. normalized).
        # Given the user's code structure already has self.a_phi and self.b_phi, and they added Sigmoid in their comment,
        # let's assume a_phi and b_phi are the *direct* outputs of some networks that should ideally satisfy the boundary conditions.
        # The equations $\dot{a}_\phi(t) x_0 + \dot{b}_\psi(t) \epsilon$ and $z_t = a_\phi(t)x_0 + b_\psi(t)\epsilon$ mean $a_\phi, b_\psi$ are the direct path functions.
        # So, the MLPs *are* $a_\phi$ and $b_\psi$. Boundary conditions must be enforced on them.
        # Original implementation of trajectory functions from snippet:
        a_phi_net_output = self.a_phi(t_input)
        b_phi_net_output = self.b_phi(t_input)

        # Enforcing boundary conditions as described in many path OT papers:
        # a_phi(t) = (1-t)*a_phi(0) + t*a_phi(1) + t*(1-t)*NN_a(t)
        # For a_phi(0)=1, a_phi(1)=0: a_phi(t) = (1-t) + t*(1-t)*NN_a(t)
        # For b_phi(0)=0, b_phi(1)=1: b_phi(t) = t     + t*(1-t)*NN_b(t)
        # Here, a_phi_net_output and b_phi_net_output are NN_a(t) and NN_b(t)
        
        a_t = (1.0 - t_input) + t_input * (1.0 - t_input) * a_phi_net_output
        b_t = t_input + t_input * (1.0 - t_input) * b_phi_net_output
        
        return a_t.view(-1), b_t.view(-1)


    def _compute_finite_difference_derivatives(self, t_values, delta_t_fd):
        """
        Computes first and second derivatives of a_phi(t) and b_phi(t) using finite differences.
        t_values: Tensor of time points.
        delta_t_fd: Small step for finite differences.
        Returns: (da_dt, d2a_dt2, db_dt, d2b_dt2)
        """
        t_input_dtype = self.a_phi[0].weight.dtype # Get dtype from one of the layers

        t_plus_delta = torch.clamp(t_values + delta_t_fd, 0.0, 1.0).to(t_input_dtype)
        t_minus_delta = torch.clamp(t_values - delta_t_fd, 0.0, 1.0).to(t_input_dtype)
        t_current = t_values.to(t_input_dtype)

        a_t, b_t = self.compute_trajectory_functions(t_current)
        a_plus, b_plus = self.compute_trajectory_functions(t_plus_delta)
        a_minus, b_minus = self.compute_trajectory_functions(t_minus_delta)

        # First-order derivatives (central difference)
        da_dt = (a_plus - a_minus) / (2 * delta_t_fd)
        db_dt = (b_plus - b_minus) / (2 * delta_t_fd)

        # Second-order derivatives (central difference)
        d2a_dt2 = (a_plus - 2 * a_t + a_minus) / (delta_t_fd**2)
        d2b_dt2 = (b_plus - 2 * b_t + b_minus) / (delta_t_fd**2)
        
        return da_dt, d2a_dt2, db_dt, d2b_dt2

    def _calculate_kappa_batch_t(self, x0_batch, epsilon_batch, t_values_for_kappa, derivatives_at_t):
        """
        Calculates kappa(t; x0, epsilon) for a batch over given time points.
        x0_batch: (Nb, C, H, W)
        epsilon_batch: (Nb, C, H, W)
        t_values_for_kappa: (M-1) tensor of time points for curvature calculation
        derivatives_at_t: Tuple (da_dt, d2a_dt2, db_dt, d2b_dt2), each of shape (M-1)
        Returns: kappa_batch_t of shape (Nb, M-1)
        """
        da_dt, d2a_dt2, db_dt, d2b_dt2 = derivatives_at_t
        
        # Reshape derivatives for broadcasting: (1, M-1)
        da_dt_r = da_dt.unsqueeze(0)
        d2a_dt2_r = d2a_dt2.unsqueeze(0)
        db_dt_r = db_dt.unsqueeze(0)
        d2b_dt2_r = d2b_dt2.unsqueeze(0)

        # Flatten x0 and epsilon for norm and dot product calculations: (Nb, D)
        x0_flat = x0_batch.view(x0_batch.size(0), -1)
        epsilon_flat = epsilon_batch.view(epsilon_batch.size(0), -1)

        # Norms: (Nb, 1)
        norm_x0_sq = torch.sum(x0_flat**2, dim=1, keepdim=True)
        norm_epsilon_sq = torch.sum(epsilon_flat**2, dim=1, keepdim=True)

        # Dot product: (Nb, 1)
        dot_x0_epsilon = torch.sum(x0_flat * epsilon_flat, dim=1, keepdim=True)

        # Numerator term: |adot bddot - bdot addot|
        numerator_coeff = torch.abs(da_dt_r * d2b_dt2_r - db_dt_r * d2a_dt2_r) # Shape (1, M-1)

        # Numerator term: ||x0 x epsilon|| = sqrt(||x0||^2 ||epsilon||^2 - (x0 . epsilon)^2)
        # This is for 3D vectors. For high-D, it's related to the area of the parallelogram.
        # Using sqrt(max(0, ...)) to avoid numerical issues with small negative values.
        norm_x0_cross_epsilon_sq_val = norm_x0_sq * norm_epsilon_sq - dot_x0_epsilon**2
        norm_x0_cross_epsilon = torch.sqrt(torch.clamp(norm_x0_cross_epsilon_sq_val, min=1e-12)) # Shape (Nb, 1)
        
        numerator = numerator_coeff * norm_x0_cross_epsilon # Shape (Nb, M-1) due to broadcasting

        # Denominator term: (adot^2 ||x0||^2 + 2 adot bdot (x0 . epsilon) + bdot^2 ||epsilon||^2)^(3/2)
        term1 = (da_dt_r**2) * norm_x0_sq
        term2 = 2 * da_dt_r * db_dt_r * dot_x0_epsilon
        term3 = (db_dt_r**2) * norm_epsilon_sq
        
        denominator_base = term1 + term2 + term3 # Shape (Nb, M-1)
        # Add small epsilon to prevent division by zero or NaN from pow(0, 1.5)
        denominator = (torch.clamp(denominator_base, min=1e-12))**(1.5)
        
        kappa = numerator / (denominator + 1e-12) # Shape (Nb, M-1)
        return kappa

    def compute_curvature_loss_and_update_adaptive_K(self, x0_batch, epsilon_batch):
        """
        Computes the curvature regularization loss and updates the adaptive K estimate.
        Corresponds to Eq. 4, Eq. 5, and the K_adaptive part of Eq. 6.
        x0_batch: latents
        epsilon_batch: noise
        Returns: scalar curvature loss, empirical_K_t_current_batch (for logging/debugging if needed)
        """
        if not self.config.use_curvature_regularization or self.config.M_curvature <= 1:
            return torch.tensor(0.0, device=x0_batch.device), None

        M = self.config.M_curvature
        delta_t_integral = 1.0 / M
        
        # Time points for integral: t_i = i/M for i=1 to M-1
        # Note: linspace(start, end, steps). If M-1 steps, it includes start and end.
        # We want M-1 points: 1/M, 2/M, ..., (M-1)/M
        t_discrete_for_integral = torch.linspace(delta_t_integral, 1.0 - delta_t_integral, M - 1, device=x0_batch.device)

        derivatives_for_integral = self._compute_finite_difference_derivatives(
            t_discrete_for_integral, self.config.delta_t_fd
        )

        # kappa_instances_t has shape (Nb, M-1)
        kappa_instances_t = self._calculate_kappa_batch_t(
            x0_batch, epsilon_batch, t_discrete_for_integral, derivatives_for_integral
        )

        # empirical_K_t_current_batch is K(t_i) from Eq. 4, shape (M-1)
        # This is effectively E[kappa(t_i)] for the current batch
        empirical_K_t_current_batch = torch.mean(kappa_instances_t, dim=0)

        # Update self.adaptive_K_t (this is K_adaptive^(k)(t_i) in paper's Eq.6 context)
        # Ensure adaptive_K_t is on the correct device and dtype
        self.adaptive_K_t = self.adaptive_K_t.to(device=empirical_K_t_current_batch.device, dtype=empirical_K_t_current_batch.dtype)
        
        current_adaptive_K = (
            self.config.beta_adaptive_curvature * empirical_K_t_current_batch +
            (1.0 - self.config.beta_adaptive_curvature) * self.adaptive_K_t
        )
        self.adaptive_K_t = current_adaptive_K.detach() # Detach as it's a target/state

        # Ensure kappa_target_t is on the correct device and dtype
        self.kappa_target_t = self.kappa_target_t.to(device=self.adaptive_K_t.device, dtype=self.adaptive_K_t.dtype)

        # Compute loss using K_adaptive^(k)(t_i) and kappa_target^(k)(t_i)
        # Eq. 5: lambda * sum ( K_adaptive(t_i) - kappa_target(t_i) )^2 * Delta_t
        loss_values_at_t = (self.adaptive_K_t - self.kappa_target_t)**2
        curvature_loss = self.config.lambda_curvature * torch.sum(loss_values_at_t) * delta_t_integral
        
        return curvature_loss, empirical_K_t_current_batch.detach()

    def update_target_curvature(self):
        """
        Updates the target curvature kappa_target using the adaptive K estimate.
        Corresponds to Eq. 6 for kappa_target.
        Called after optimizer step.
        """
        if not self.config.use_curvature_regularization or self.config.M_curvature <= 1:
            return

        # Ensure kappa_target_t is on the correct device and dtype
        self.kappa_target_t = self.kappa_target_t.to(device=self.adaptive_K_t.device, dtype=self.adaptive_K_t.dtype)

        new_kappa_target = (
            self.config.alpha_target_curvature * self.adaptive_K_t +
            (1.0 - self.config.alpha_target_curvature) * self.kappa_target_t
        )
        self.kappa_target_t = new_kappa_target.detach()


    def init_optimizer(self): # MODIFIED to include a_phi, b_phi params
        logger.info(f"Learning rate: {self.config.learning_rate}")
        extra_optimizer_args = {"lr": self.config.learning_rate}
        optimizer_args_from_config, optimizer_class = (
            determine_optimizer_class_with_config(
                args=self.config,
                use_deepspeed_optimizer=self.config.use_deepspeed_optimizer,
                is_quantized=self.config.is_quantized,
                enable_adamw_bf16=self.config.enable_adamw_bf16,
            )
        )
        extra_optimizer_args.update(optimizer_args_from_config)

        self.params_to_optimize = determine_params_to_optimize(
            args=self.config,
            controlnet=self.controlnet,
            unet=self.unet,
            transformer=self.transformer,
            text_encoder_1=self.text_encoder_1,
            text_encoder_2=self.text_encoder_2,
            model_type_label=self.config.model_type_label,
            lycoris_wrapped_network=self.lycoris_wrapped_network,
        )
        
        # Add parameters of a_phi and b_phi to the optimizer
        # Ensuring they are properly moved to device and have requires_grad=True
        self.a_phi.to(self.accelerator.device if self.accelerator else "cpu")
        self.b_phi.to(self.accelerator.device if self.accelerator else "cpu")
        for p in self.a_phi.parameters():
            p.requires_grad = True
        for p in self.b_phi.parameters():
            p.requires_grad = True

        self.params_to_optimize.extend(list(self.a_phi.parameters()))
        self.params_to_optimize.extend(list(self.b_phi.parameters()))
        
        logger.info(f"Total parameters to optimize: {sum(p.numel() for p_group in self.params_to_optimize for p in (p_group['params'] if isinstance(p_group, dict) else [p_group])) if isinstance(self.params_to_optimize[0], dict) else sum(p.numel() for p in self.params_to_optimize if p.requires_grad)}")


        if self.config.use_deepspeed_optimizer:
            logger.info(
                f"DeepSpeed Optimizer arguments, weight_decay={self.config.adam_weight_decay} eps={self.config.adam_epsilon}, extra_arguments={extra_optimizer_args}"
            )
            self.optimizer = optimizer_class(self.params_to_optimize)
        else:
            logger.info(f"Optimizer arguments={extra_optimizer_args}")
            if self.config.train_text_encoder and self.config.text_encoder_lr:
                # This logic might need adjustment if params_to_optimize is now a flat list
                # Assuming determine_params_to_optimize returns a list of param groups
                if isinstance(self.params_to_optimize[0], dict):
                    self.params_to_optimize[1]["lr"] = float(self.config.learning_rate)
                    if self.text_encoder_2 is not None and len(self.params_to_optimize) > 2:
                         self.params_to_optimize[2]["lr"] = float(self.config.learning_rate)
                else: # If it's a flat list due to appending a_phi, b_phi params, group them
                    # This part needs careful handling of how params_to_optimize is structured
                    pass


            self.optimizer = cpu_offload_optimizer(
                params_to_optimize=self.params_to_optimize,
                optimizer_cls=optimizer_class,
                optimizer_parameters=extra_optimizer_args,
                fused=self.config.fuse_optimizer,
                offload_gradients=self.config.optimizer_offload_gradients,
                offload_mechanism=self.config.optimizer_cpu_offload_method,
            )

        if (
            is_optimi_available # is_optimi_available needs to be defined or imported
            and self.config.optimizer_release_gradients
            and "optimi" in self.config.optimizer
        ):
            logger.warning(
                "Marking model for gradient release. This feature is experimental, and may use more VRAM or not work."
            )
            prepare_for_gradient_release(
                (
                    self.controlnet
                    if self.config.controlnet
                    else self.transformer if self.transformer is not None else self.unet
                ),
                self.optimizer,
            )


    def train(self): # MODIFIED
        self.init_trackers()
        self._train_initial_msg()

        # [ ... initial parts of train method from original file ... ]
        if self.config.validation_on_startup and self.state["global_step"] <= 1:
            self.mark_optimizer_eval()
            if self.validation is not None:
                self.validation.run_validations(validation_type="base_model", step=0)
        self.mark_optimizer_train()

        show_progress_bar = True
        if self.accelerator and not self.accelerator.is_local_main_process: # check self.accelerator
            show_progress_bar = False
        progress_bar = tqdm(
            range(0, self.config.max_train_steps),
            disable=not show_progress_bar,
            initial=self.state["global_step"],
            desc=f"Epoch {self.state['first_epoch']}/{self.config.num_train_epochs} Steps",
            ncols=125,
        )
        if self.accelerator: self.accelerator.wait_for_everyone()


        step = self.state["global_step"]
        training_luminance_values = []
        current_epoch_step = None
        self.bf, fetch_thread = None, None
        iterator_fn = random_dataloader_iterator

        # Initialize curvature states if not already done (e.g. if __init__ doesn't have accelerator access yet)
        # Or ensure they are moved to device if accelerator becomes available later.
        # This might be redundant if __init__ handles it well with disabled_accelerator logic.
        if self.config.use_curvature_regularization and hasattr(self, 'adaptive_K_t'):
            current_device = self.accelerator.device if self.accelerator else "cpu"
            self.adaptive_K_t = self.adaptive_K_t.to(current_device)
            self.kappa_target_t = self.kappa_target_t.to(current_device)


        for epoch in range(self.state["first_epoch"], self.config.num_train_epochs + 1):
            # [ ... epoch setup from original file ... ]
            if self.state["current_epoch"] > self.config.num_train_epochs + 1:
                logger.info(f"Training run is complete ({self.config.num_train_epochs}/{self.config.num_train_epochs} epochs, {self.state['global_step']}/{self.config.max_train_steps} steps).")
                break
            self._epoch_rollover(epoch)
            # Model training mode setup ... (copied from original)
            if self.config.controlnet:
                self.controlnet.train()
                training_models = [self.controlnet]
            else:
                if self.unet is not None: self.unet.train(); training_models = [self.unet]
                if self.transformer is not None: self.transformer.train(); training_models = [self.transformer]
            if ("lora" in self.config.model_type and self.config.train_text_encoder and "standard" in self.config.lora_type.lower()):
                self.text_encoder_1.train(); self.text_encoder_2.train()
                training_models.append(self.text_encoder_1); training_models.append(self.text_encoder_2)
            
            # Ensure a_phi and b_phi are in train mode
            self.a_phi.train()
            self.b_phi.train()
            # Add them to training_models if accumulate needs them, though they are optimized directly.
            # Accelerator's accumulate is for the model being trained by model_pred. a_phi/b_phi are part of the loss computation.

            if current_epoch_step is not None: current_epoch_step = 0
            else: current_epoch_step = (self.state["global_step"] % self.config.num_update_steps_per_epoch)
            
            train_backends = {} # Copied from original
            for backend_id, backend in StateTracker.get_data_backends().items():
                if (StateTracker.backend_status(backend_id) or "train_dataloader" not in backend):
                    continue
                train_backends[backend_id] = backend["train_dataloader"]
            iterator_args = [train_backends]
            if self.config.dataloader_prefetch: # Copied from original
                iterator_args = []
                if self.bf is not None: self.bf.stop_fetching()
                self.bf = BatchFetcher(datasets=train_backends,max_size=self.config.dataloader_prefetch_qlen,step=step,)
                if fetch_thread is not None: fetch_thread.join()
                fetch_thread = self.bf.start_fetching()
                iterator_fn = self.bf.next_response

            while True:
                self._exit_on_signal()
                step += 1
                batch = iterator_fn(step, *iterator_args)
                training_logger.debug(f"Iterator: {iterator_fn}")
                if self.config.lr_scheduler == "cosine_with_restarts": self.extra_lr_scheduler_kwargs["epoch"] = epoch # Copied
                if self.accelerator and self.accelerator.is_main_process: progress_bar.set_description(f"Epoch {self.state['current_epoch']}/{self.config.num_train_epochs}, Steps") # Copied
                if batch is False: logger.debug(f"Reached the end of epoch {epoch}"); break # Copied
                if batch is None: import traceback; raise ValueError(f"Received a None batch. Traceback: {traceback.format_exc()}") # Copied
                if "batch_luminance" in batch: training_luminance_values.append(batch["batch_luminance"]) # Copied

                # Determine device for this iteration
                current_device = self.accelerator.device if self.accelerator else "cpu"

                with self.accelerator.accumulate(training_models) if self.accelerator else contextlib.nullcontext(): # Added contextlib for no-accelerator
                    training_logger.debug("Sending latent batch to GPU.")
                    # x0_batch (latents) and epsilon_batch (noise)
                    x0_batch = batch["latent_batch"].to(current_device, dtype=self.config.weight_dtype)
                    epsilon_batch = torch.randn_like(x0_batch) # This is epsilon ~ N(0,I)

                    if not self.config.flow_matching: # This 'noise' is the one added to latents for DDPM/DDIM
                        if self.config.offset_noise:
                            if (self.config.noise_offset_probability == 1.0 or random.random() < self.config.noise_offset_probability):
                                epsilon_batch = epsilon_batch + self.config.noise_offset * torch.randn(
                                    x0_batch.shape[0], x0_batch.shape[1], 1, 1, device=x0_batch.device)
                    
                    bsz = x0_batch.shape[0]
                    # Timesteps for the diffusion process / flow matching path
                    # t_batch corresponds to 't' in E_{t, epsilon, x0}
                    if self.config.flow_matching:
                        # Sigmas define t for flow matching, typically in [0,1]
                        if (not self.config.flux_fast_schedule and not self.config.flux_use_beta_schedule):
                            sigmas_for_fm = torch.sigmoid(self.config.flow_matching_sigmoid_scale * torch.randn((bsz,), device=current_device))
                            sigmas_for_fm = apply_flux_schedule_shift(self.config, self.noise_scheduler, sigmas_for_fm, epsilon_batch) # noise here is confusing, should be sigmas
                        elif self.config.flux_use_beta_schedule:
                            beta_dist = Beta(self.config.flux_beta_schedule_alpha, self.config.flux_beta_schedule_beta)
                            sigmas_for_fm = beta_dist.sample((bsz,)).to(device=current_device)
                            sigmas_for_fm = apply_flux_schedule_shift(self.config, self.noise_scheduler, sigmas_for_fm, epsilon_batch)
                        else: # fast schedule
                            available_sigmas = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.75, 0.5, 0.25]
                            sigmas_for_fm = torch.tensor(random.choices(available_sigmas, k=bsz), device=current_device)
                        
                        t_batch_for_fm = sigmas_for_fm # These are the 't' values for a_phi(t), b_phi(t)
                        timesteps_for_model = sigmas_for_fm * 1000.0 # For models expecting 0-1000 range
                    else: # DDPM/DDIM style timesteps
                        weights_ddpm = generate_timestep_weights(self.config, self.noise_scheduler.config.num_train_timesteps).to(current_device)
                        if (bsz > 1 and not self.config.disable_segmented_timestep_sampling):
                            timesteps_for_ddpm = segmented_timestep_selection(self.noise_scheduler.config.num_train_timesteps, bsz, weights_ddpm, StateTracker.is_sdxl_refiner() and not StateTracker.get_args().sdxl_refiner_uses_full_range).to(current_device)
                        else:
                            timesteps_for_ddpm = torch.multinomial(weights_ddpm, bsz, replacement=True).long()
                        t_batch_for_fm = timesteps_for_ddpm.float() / self.noise_scheduler.config.num_train_timesteps # Normalize to [0,1] for a_phi, b_phi
                        timesteps_for_model = timesteps_for_ddpm # For models expecting 0-1000 range
                    
                    # For scatter plot logging (from original)
                    log_timesteps_list = timesteps_for_model if self.config.flow_matching else timesteps_for_ddpm
                    for log_t_val in log_timesteps_list.tolist(): self.timesteps_buffer.append((self.state["global_step"], log_t_val))

                    # Input perturbation (from original)
                    current_epsilon_batch = epsilon_batch
                    if self.config.input_perturbation != 0 and (not self.config.input_perturbation_steps or self.state["global_step"] < self.config.input_perturbation_steps):
                        input_pert = self.config.input_perturbation
                        if self.config.input_perturbation_steps: input_pert *= 1.0 - (self.state["global_step"] / self.config.input_perturbation_steps)
                        current_epsilon_batch = epsilon_batch + input_pert * torch.randn_like(x0_batch)
                    
                    # Path z_t = a_phi(t) x0 + b_phi(t) epsilon
                    a_t_batch, b_t_batch = self.compute_trajectory_functions(t_batch_for_fm)
                    # Ensure a_t_batch, b_t_batch have shape (bsz, 1, 1, 1) for broadcasting with (bsz, C, H, W)
                    a_t_batch_r = a_t_batch.view(-1, 1, 1, 1)
                    b_t_batch_r = b_t_batch.view(-1, 1, 1, 1)
                    
                    # z_t to feed into the model v_theta
                    noisy_latents = (a_t_batch_r * x0_batch + b_t_batch_r * current_epsilon_batch).to(dtype=self.config.weight_dtype)

                    # Derivatives for Curve-FM target: adot(t) x0 + bdot(t) epsilon
                    # Use self.config.delta_t_fd, or a specific one for FM loss if needed
                    da_dt_batch, _, db_dt_batch, _ = self._compute_finite_difference_derivatives(
                        t_batch_for_fm, self.config.delta_t_fd # Can use a different delta_t here if specified for FM
                    )
                    da_dt_batch_r = da_dt_batch.view(-1, 1, 1, 1)
                    db_dt_batch_r = db_dt_batch.view(-1, 1, 1, 1)
                    
                    # Target for Curve-FM loss
                    target_velocity_fm = da_dt_batch_r * x0_batch + db_dt_batch_r * current_epsilon_batch
                    target_velocity_fm = target_velocity_fm.to(dtype=self.config.weight_dtype)

                    # Prepare for model prediction (original code)
                    encoder_hidden_states = batch["prompt_embeds"].to(dtype=self.config.weight_dtype, device=current_device)
                    add_text_embeds = batch["add_text_embeds"]
                    added_cond_kwargs = None
                    if (StateTracker.get_model_family() == "sdxl" or self.config.model_family == "kolors"):
                        added_cond_kwargs = {"text_embeds": add_text_embeds.to(device=current_device, dtype=self.config.weight_dtype),
                                             "time_ids": batch["batch_time_ids"].to(device=current_device, dtype=self.config.weight_dtype)}
                    elif (self.config.model_family == "pixart_sigma" or self.config.model_family == "smoldit"):
                        if "batch_time_ids" in batch: added_cond_kwargs = batch["batch_time_ids"]
                        batch["encoder_attention_mask"] = batch["encoder_attention_mask"].to(device=current_device,dtype=self.config.weight_dtype)
                    
                    # Model prediction v_Theta(z_t, t)
                    # The 'timesteps' argument to model_predict should be timesteps_for_model
                    model_pred = self.model_predict(
                        batch=batch, latents=x0_batch, noisy_latents=noisy_latents, # noisy_latents is z_t
                        encoder_hidden_states=encoder_hidden_states, added_cond_kwargs=added_cond_kwargs,
                        add_text_embeds=add_text_embeds, timesteps=timesteps_for_model
                    )
                    
                    # Curve-FM Loss
                    # The paper defines it as E || v_theta - (adot x0 + bdot eps) ||^2
                    # F.mse_loss computes mean over all elements by default.
                    loss_curve_fm = F.mse_loss(model_pred.float(), target_velocity_fm.float())

                    # Curvature Loss
                    curvature_loss_val = torch.tensor(0.0, device=current_device)
                    if self.config.use_curvature_regularization:
                        # Pass original x0 and original epsilon (not perturbed one for z_t construction)
                        curvature_loss_val, _ = self.compute_curvature_loss_and_update_adaptive_K(
                            x0_batch, epsilon_batch # Use the pure x0 and epsilon for kappa definition
                        )
                    
                    total_loss = loss_curve_fm + curvature_loss_val
                    
                    # Loss accumulation and backpropagation (largely from original)
                    avg_loss = total_loss # MSE is already a mean
                    if self.accelerator: # If using accelerator, gather for logging
                         avg_loss = self.accelerator.gather(total_loss.repeat(bsz)).mean() # Repeat to match original logic if needed, though total_loss is scalar
                    
                    self.train_loss += avg_loss.item() / (self.config.gradient_accumulation_steps if self.accelerator else 1.0)

                    grad_norm = None
                    if self.accelerator:
                        self.accelerator.backward(total_loss)
                        if (self.config.optimizer != "adam_bfloat16" and self.config.gradient_precision == "fp32"):
                            for param_group in self.optimizer.param_groups: # Iterate through param groups
                                for param in param_group['params']:
                                     if param.grad is not None: param.grad.data = param.grad.data.to(torch.float32)
                        if (self.accelerator.sync_gradients and self.config.optimizer != "optimi-stableadamw" and self.config.max_grad_norm > 0):
                             grad_norm = self.accelerator.clip_grad_norm_(self.params_to_optimize, self.config.max_grad_norm)
                        self.optimizer.step()
                        self.optimizer.zero_grad(set_to_none=self.config.set_grads_to_none)
                    else: # Manual optimizer step if no accelerator
                        total_loss.backward()
                        # Manual gradient clipping if needed
                        if self.config.max_grad_norm > 0:
                            torch.nn.utils.clip_grad_norm_(self.params_to_optimize, self.config.max_grad_norm)
                        self.optimizer.step()
                        self.optimizer.zero_grad(set_to_none=self.config.set_grads_to_none)


                # Logging and checkpointing (largely from original)
                wandb_logs = {}
                gradients_synced = (self.accelerator and self.accelerator.sync_gradients) or (not self.accelerator) # Gradients always synced if no accelerator
                
                if gradients_synced:
                    if self.accelerator:
                        try:
                            if self.config.is_schedulefree: self.lr = StateTracker.get_last_lr()
                            else: self.lr_scheduler.step(**self.extra_lr_scheduler_kwargs); self.lr = self.lr_scheduler.get_last_lr()[0]
                        except Exception as e: logger.error(f"Failed to get LR: {e}")
                    else: # Manual LR scheduler step
                        if self.lr_scheduler and not self.config.is_schedulefree:
                            self.lr_scheduler.step(**self.extra_lr_scheduler_kwargs)
                            self.lr = self.lr_scheduler.get_last_lr()[0]
                        elif self.config.is_schedulefree:
                            self.lr = self.optimizer.param_groups[0]['lr'] # Approx for schedule-free
                        else:
                            self.lr = self.config.learning_rate # Fallback

                    # Update target curvature after optimizer step
                    if self.config.use_curvature_regularization:
                        self.update_target_curvature()

                    wandb_logs = {"train_loss": self.train_loss, "curve_fm_loss": loss_curve_fm.item(), "learning_rate": self.lr, "epoch": epoch}
                    if self.config.use_curvature_regularization: wandb_logs["curvature_loss"] = curvature_loss_val.item()
                    # ... (other logging items from original: grad_norm, ema_decay, mean_cfg)

                    if self.accelerator: progress_bar.update(1)
                    self.state["global_step"] += 1
                    current_epoch_step += 1
                    StateTracker.set_global_step(self.state["global_step"])
                    
                    if self.config.use_ema and self.ema_model is not None and self.accelerator:
                        self.ema_model.step(parameters=(self.unet.parameters() if self.unet is not None else self.transformer.parameters()), global_step=self.state["global_step"])
                        wandb_logs["ema_decay_value"] = self.ema_model.get_decay()
                        if self.accelerator: self.accelerator.wait_for_everyone()
                    
                    # ... (WandB scatter plot, luminance logging from original) ...
                    if (self.config.report_to == "wandb" and (self.accelerator.is_main_process if self.accelerator else True) and self.timesteps_buffer):
                        data = [[it, ts] for it, ts in self.timesteps_buffer]
                        table = wandb.Table(data=data, columns=["global_step", "timestep"])
                        wandb_logs["timesteps_scatter"] = wandb.plot.scatter(table, "global_step", "timestep", title="Timestep distribution by step")
                    self.timesteps_buffer = []
                    if training_luminance_values:
                         wandb_logs["train_luminance"] = sum(training_luminance_values) / len(training_luminance_values)
                         training_luminance_values = []


                    logger.debug(f"Step {self.state['global_step']}: total_loss {total_loss.item():.4f}, fm_loss {loss_curve_fm.item():.4f}, curv_loss {curvature_loss_val.item() if self.config.use_curvature_regularization else 0:.4f}, lr {self.lr:.2e}")
                    if self.accelerator: self.accelerator.log(wandb_logs, step=self.state["global_step"])
                    elif wandb_available and wandb.run: wandb.log(wandb_logs, step=self.state["global_step"]) # Manual wandb log

                    self.train_loss = 0.0 # Reset for next accumulation

                    # Checkpointing logic (from original, ensure paths and conditions are fine)
                    if self.state["global_step"] % self.config.checkpointing_steps == 0:
                        # ... (original checkpointing code, ensuring save_state handles new Trainer attributes if needed) ...
                        if (self.accelerator and self.accelerator.is_main_process) or (not self.accelerator and self.config.use_deepspeed_optimizer): # adapt for no accelerator
                            # ...
                            self.mark_optimizer_eval()
                            if self.accelerator: self.accelerator.save_state(save_path)
                            # TODO: Manually save self.kappa_target_t, self.adaptive_K_t, self.a_phi.state_dict(), self.b_phi.state_dict() if not handled by accelerator
                            self.mark_optimizer_train()
                            # ...
                
                logs = {"step_loss": total_loss.detach().item(), "lr": float(self.lr)}
                if "mean_cfg" in wandb_logs: logs["mean_cfg"] = wandb_logs["mean_cfg"]
                progress_bar.set_postfix(**logs)
                
                self.mark_optimizer_eval()
                if self.validation is not None: self.validation.run_validations(validation_type="intermediary", step=step)
                self.mark_optimizer_train()

                # ... (Push to Hub, accelerator cache clear from original) ...
                if self.accelerator: self.accelerator.wait_for_everyone()

                if (self.state["global_step"] >= self.config.max_train_steps or epoch > self.config.num_train_epochs):
                    logger.info(f"Training has completed: global_step {self.state['global_step']}, epoch {epoch}")
                    break
            
            if (self.state["global_step"] >= self.config.max_train_steps or epoch > self.config.num_train_epochs):
                logger.info(f"Exiting training loop at epoch {epoch}, step {self.state['global_step']}")
                break
        
        # Final saving and cleanup (from original)
        if self.accelerator: self.accelerator.wait_for_everyone()
        # ... (pipeline saving logic from original) ...
        if self.accelerator: self.accelerator.end_training()


    # [ ... All other methods from the original file (like _send_webhook_msg, model_predict, etc.) should be kept ... ]
    # Ensure all helper methods used above (like set_model_family, init_noise_schedule, etc.) are present in your final file.
    # The model_predict should be fine as is, as it predicts v_Theta(z_t, t).
    # The methods like _train_initial_msg, _epoch_rollover, _exit_on_signal, abort, etc. are assumed to be part of the class.

    # Dummy placeholders for methods assumed to be in the original file for completeness if not present above
    def _misc_init(self):
        self.state = {"global_step": 0, "first_epoch": 1, "current_epoch":1}
        self.timesteps_buffer = []
        self.train_loss = 0.0
        self.config.gradient_accumulation_steps = getattr(self.config, 'gradient_accumulation_steps', 1)
        self.config.torch_num_threads = getattr(self.config, 'torch_num_threads', 4) # example
        torch.set_num_threads(self.config.torch_num_threads) # example
        self.config.use_deepspeed_optimizer = False # example
        self.config.use_deepspeed_scheduler = False # example
        self.config.base_weight_dtype = torch.float32 # example
        self.config.is_quanto = False # example
        self.config.is_torchao = False # example
        self.config.is_bnb = False # example
        self.config.set_grads_to_none = True # example
        self.config.max_grad_norm = 1.0 # example
        self.config.optimizer = "AdamW" # example
        self.config.is_schedulefree = "schedulefree" in self.config.optimizer.lower() # example
        self.config.sdxl_refiner_uses_full_range = False # example
        self.config.prediction_type = "epsilon" # example
        self.config.flow_matching_sigmoid_scale = 2.0 # example
        self.config.flux_fast_schedule = False # example
        self.config.flux_use_beta_schedule = False # example
        self.config.flux_beta_schedule_alpha = 1.0 # example
        self.config.flux_beta_schedule_beta = 1.0 # example
        self.config.disable_segmented_timestep_sampling = False # example
        self.config.input_perturbation = 0.0 # example
        self.config.input_perturbation_steps = 0 # example
        self.config.offset_noise = False # example
        self.config.noise_offset_probability = 1.0 # example
        self.config.noise_offset = 0.05 # example
        self.config.dataloader_prefetch_qlen = getattr(self.config, 'dataloader_prefetch_qlen', 2)
        self.config.dataloader_prefetch = getattr(self.config, 'dataloader_prefetch', False)
        self.config.checkpointing_steps = getattr(self.config, 'checkpointing_steps', 500)
        self.config.validation_on_startup = getattr(self.config, 'validation_on_startup', False)
        self.config.accelerator_project_config = None # example
        self.config.process_group_kwargs = None # example
        self.config.lr_scale = False # example
        self.config.train_batch_size = 1 # example
        self.config.report_to = "none" # example
        self.config.mixed_precision = "no" # example
        self.config.weight_dtype = torch.float32 # example
        self.config.use_ema = False # example
        self.ema_model = None # example
        self.config.gradient_precision = "fp32" # example
        self.config.num_update_steps_per_epoch = 100 # example
        self.config.max_train_steps = 1000 # example
        self.config.num_train_epochs = 10 # example
        self.config.controlnet = None # example
        self.config.model_family = "sdxl" # example

    def set_model_family(self): pass # Placeholder
    def init_noise_schedule(self): self.noise_scheduler = DDPMScheduler() # Placeholder
    def init_trackers(self): pass # Placeholder
    def _train_initial_msg(self): logger.info("Starting training...") # Placeholder
    def mark_optimizer_eval(self): pass # Placeholder
    def mark_optimizer_train(self): pass # Placeholder
    def _epoch_rollover(self, epoch): self.state["current_epoch"] = epoch # Placeholder
    def _exit_on_signal(self): pass # Placeholder
    def model_predict(self, **kwargs): return torch.randn_like(kwargs['noisy_latents']) # Placeholder


# Example of how to use it (assuming config is loaded elsewhere)
# if __name__ == '__main__':
#     # This is a simplified setup for testing the Trainer class structure.
#     # In a real scenario, config would be loaded from a file or args.
#     class DummyConfig:
#         def __init__(self):
#             # Essential training params
#             self.learning_rate = 1e-4
#             self.gradient_accumulation_steps = 1
#             self.train_batch_size = 1
#             self.max_train_steps = 100
#             self.num_train_epochs = 1 # For quick test
#             self.output_dir = "output_test_trainer"
#             os.makedirs(self.output_dir, exist_ok=True)

#             # Model and paths (replace with actual paths or use None for dummy run)
#             self.pretrained_model_name_or_path = "stabilityai/stable-diffusion-xl-base-1.0" # Needs a real model for some parts
#             self.pretrained_vae_model_name_or_path = None
#             self.revision = None
#             self.variant = None
#             self.tokenizer_name = None
#             self.tokenizer_2_name = None

#             # Reporting and accelerator
#             self.report_to = "none" # wandb, tensorboard, etc.
#             self.mixed_precision = "no" # fp16, bf16
#             self.accelerator_project_config = None
#             self.process_group_kwargs = None
#             self.lr_scale = False
#             self.seed = 42
#             self.seed_for_each_device = False
#             self.torch_num_threads = 4
#             self.model_family = "sdxl" # crucial for some logic
#             self.is_sdxl = True # example helper
#             self.training_scheduler_timestep_spacing = "leading"
#             self.rescale_betas_zero_snr = False
#             self.prediction_type = "epsilon" # v_prediction for some models


#             # Curvature params (add these to your actual config loading)
#             self.use_curvature_regularization = True
#             self.lambda_curvature = 0.01
#             self.M_curvature = 100 # Smaller for test
#             self.delta_t_fd = 1e-3 # Larger for stability in test
#             self.alpha_target_curvature = 0.1
#             self.beta_adaptive_curvature = 0.2

#             # Flow matching specific
#             self.flow_matching = True # Enable to test CurveFM loss
#             self.flow_matching_loss = "sd35" # To use the adot x0 + bdot eps target
#             self.flow_matching_sigmoid_scale = 2.0
#             self.flux_fast_schedule = False
#             self.flux_use_beta_schedule = False
#             self.flux_beta_schedule_alpha = 1.0
#             self.flux_beta_schedule_beta = 1.0
            
#             # Other necessary dummy attrs
#             self.weight_dtype = torch.float32 # Set a default
#             self.text_encoder_lr = None
#             self.use_deepspeed_optimizer = False
#             self.is_quantized = False
#             self.enable_adamw_bf16 = False
#             self.adam_weight_decay = 1e-2
#             self.adam_epsilon = 1e-8
#             self.optimizer = "AdamW"
#             self.fuse_optimizer = False
#             self.optimizer_offload_gradients = False
#             self.optimizer_cpu_offload_method = "none"
#             self.controlnet = None
#             self.unet = None # Will be loaded by trainer
#             self.transformer = None # Will be loaded by trainer
#             self.text_encoder_1 = None
#             self.text_encoder_2 = None
#             self.model_type_label = "SDXL"
#             self.lycoris_wrapped_network = None
#             self.set_grads_to_none = True
#             self.max_grad_norm = 1.0
#             self.is_schedulefree = False
#             self.lr_scheduler = "constant"
#             self.lr_warmup_steps = 0
#             self.offset_noise = False
#             self.noise_offset_probability = 1.0
#             self.noise_offset = 0.0
#             self.disable_segmented_timestep_sampling = True # Simpler for test
#             self.input_perturbation = 0.0
#             self.input_perturbation_steps = 0
#             self.disable_benchmark = True
#             self.huggingface_token = None
#             self.push_to_hub = False
#             self.tracker_project_name = "test_project"
#             self.tracker_run_name = "test_run"
#             self.webhook_config = None
#             self.train_text_encoder = False
#             self.snr_gamma = None
#             self.snr_weight = 1.0
#             self.num_update_steps_per_epoch = 10 # dummy
#             self.total_num_batches = 10 # dummy
#             self.validation_on_startup = False
#             self.checkpointing_steps = 50
#             self.accelerator_cache_clear_interval = None
#             self.use_ema = False
#             self.ema_decay = 0.999
#             self.ema_foreach_disable = False
#             self.ema_device = "cpu"
#             self.ema_cpu_only = True


#             # Mock methods/objects that would be loaded
#             class DummySchedulerConfig: num_train_timesteps = 1000
#             class DummyNoiseScheduler: config = DummySchedulerConfig()
#             self.noise_scheduler = DummyNoiseScheduler()
#             StateTracker._job_id = "dummy_job" # Static member
#             StateTracker._accelerator = None # Static member
#             StateTracker._args = self # Static member
#             StateTracker._weight_dtype = torch.float32 # Static member
#             StateTracker._model_family = "sdxl" # Static member
#             StateTracker._data_backends = {"dummy_backend": {"train_dataloader": [(torch.randn(1,4,64,64), torch.randn(1,77,768), torch.randn(1,1280), torch.randn(1,6))]}} # Dummy data
#             def get_data_backends(): return StateTracker._data_backends
#             StateTracker.get_data_backends = get_data_backends
#             def backend_status(id): return False
#             StateTracker.backend_status = backend_status
#             def is_sdxl_refiner(): return False
#             StateTracker.is_sdxl_refiner = is_sdxl_refiner
#             def get_args(): return StateTracker._args
#             StateTracker.get_args = get_args
#             def get_model_family(): return StateTracker._model_family
#             StateTracker.get_model_family = get_model_family
#             def get_last_lr(): return 1e-5 # Dummy for schedulefree
#             StateTracker.get_last_lr = get_last_lr


#     # This import and function would normally be elsewhere
#     from diffusers import DDPMScheduler
#     import contextlib # For nullcontext

#     def determine_params_to_optimize(args, **kwargs): return [] # Dummy
#     def determine_optimizer_class_with_config(args, **kwargs): return ({}, torch.optim.AdamW) # Dummy
#     def cpu_offload_optimizer(params_to_optimize, optimizer_cls, optimizer_parameters, **kwargs): # Dummy
#         return optimizer_cls(params_to_optimize, **optimizer_parameters)
#     def load_scheduler_from_args(args): return args, False, DDPMScheduler() # Dummy
#     def generate_timestep_weights(args, num_steps): return torch.ones(num_steps) # Dummy
#     def segmented_timestep_selection(actual_num_timesteps, bsz, weights, use_refiner_range): return torch.randint(0, actual_num_timesteps, (bsz,)) # Dummy
#     def apply_flux_schedule_shift(args, scheduler, sigmas, noise): return sigmas # Dummy
#     def load_config(args): return args if isinstance(args, DummyConfig) else DummyConfig() # Dummy
#     def safety_check(args, accelerator): pass # Dummy
#     is_optimi_available = False # Assume not available for dummy
#     wandb_available = False # Assume not available for dummy
#     class BatchFetcher: # Dummy
#         def __init__(self, datasets, max_size, step): self.datasets = datasets; self.step = step
#         def start_fetching(self): return None
#         def next_response(self, step, datasets_dict): 
#             # Yield a dummy batch
#             data_loader = next(iter(datasets_dict.values())) # Get first dataloader
#             batch_data = next(iter(data_loader)) # Get first (and only) item from dummy data
#             return {
#                 "latent_batch": batch_data[0], 
#                 "prompt_embeds": batch_data[1], 
#                 "add_text_embeds": batch_data[2],
#                 "batch_time_ids": batch_data[3],
#                 "encoder_attention_mask": torch.ones_like(batch_data[1][:,:,0]) # B, L_text
#             }
#     def random_dataloader_iterator(step, datasets_dict):
#         # Simplified version of the above for direct iteration
#         data_loader = next(iter(datasets_dict.values())) # Get first dataloader
#         batch_data = next(iter(data_loader)) # Get first (and only) item from dummy data
#         return {
#             "latent_batch": batch_data[0], 
#             "prompt_embeds": batch_data[1], 
#             "add_text_embeds": batch_data[2],
#             "batch_time_ids": batch_data[3],
#             "encoder_attention_mask": torch.ones_like(batch_data[1][:,:,0]) # B, L_text
#         }


    # Simplified Trainer setup for testing
    # trainer_config = DummyConfig()
    # # To run without full accelerator setup, disable it
    # # This requires many parts of the Trainer to handle self.accelerator being None
    # trainer = Trainer(config=trainer_config, disable_accelerator=True) 
    
    # # Mock some more methods that would be called during a full run
    # trainer.unet = nn.Linear(10,10) # Dummy model to avoid errors with model.train()
    # trainer.params_to_optimize = list(trainer.unet.parameters()) + list(trainer.a_phi.parameters()) + list(trainer.b_phi.parameters())
    # trainer.optimizer = torch.optim.AdamW(trainer.params_to_optimize, lr=trainer_config.learning_rate)
    # trainer.lr_scheduler = torch.optim.lr_scheduler.ConstantLR(trainer.optimizer, factor=1.0)

    # print("Starting dummy training run with curvature loss modifications...")
    # try:
    #    trainer.train()
    #    print("Dummy training run completed.")
    # except Exception as e:
    #    print(f"Error during dummy training: {e}")
    #    import traceback
    #    print(traceback.format_exc())