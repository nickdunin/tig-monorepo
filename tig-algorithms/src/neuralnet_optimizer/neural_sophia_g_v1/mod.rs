// neural_sophia_g_v1 — Sophia-G (Gauss-Newton-Bartlett preconditioner + per-element clip).

use anyhow::{anyhow, Result};
use cudarc::{
    driver::{CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg},
    runtime::sys::cudaDeviceProp,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::sync::Arc;
use tig_challenges::neuralnet_optimizer::*;

const THREADS_PER_BLOCK: u32 = 1024;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Hyperparameters {
    pub lr: f32, pub beta1: f32, pub beta2: f32,
    pub rho: f32, pub epsilon: f32, pub weight_decay: f32,
}

impl Default for Hyperparameters {
    fn default() -> Self {
        Self { lr: 1e-3, beta1: 0.965, beta2: 0.99, rho: 0.04, epsilon: 1e-12, weight_decay: 0.0 }
    }
}

impl Hyperparameters {
    fn from_map(m: &Option<Map<String, Value>>) -> Self {
        let mut h = Self::default();
        if let Some(m) = m {
            if let Some(v) = m.get("lr").and_then(|v| v.as_f64()) { h.lr = v as f32; }
            if let Some(v) = m.get("beta1").and_then(|v| v.as_f64()) { h.beta1 = v as f32; }
            if let Some(v) = m.get("beta2").and_then(|v| v.as_f64()) { h.beta2 = v as f32; }
            if let Some(v) = m.get("rho").and_then(|v| v.as_f64()) { h.rho = v as f32; }
            if let Some(v) = m.get("epsilon").and_then(|v| v.as_f64()) { h.epsilon = v as f32; }
            if let Some(v) = m.get("weight_decay").and_then(|v| v.as_f64()) { h.weight_decay = v as f32; }
        }
        h
    }
}

pub fn help() { println!("neural_sophia_g_v1"); }

#[derive(Clone)]
struct OptimizerState {
    m: Vec<CudaSlice<f32>>,
    h: Vec<CudaSlice<f32>>,
    hp: Hyperparameters,
}

impl OptimizerStateTrait for OptimizerState {
    fn as_any(&self) -> &dyn std::any::Any { self }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any { self }
    fn box_clone(&self) -> Box<dyn OptimizerStateTrait> { Box::new(self.clone()) }
}

pub fn solve_challenge(
    challenge: &Challenge, save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
    module: Arc<CudaModule>, stream: Arc<CudaStream>, prop: &cudaDeviceProp,
) -> Result<()> {
    let hp = Hyperparameters::from_map(hyperparameters);
    HYPERPARAMS.with(|h| *h.borrow_mut() = Some(hp));
    training_loop(challenge, save_solution, module, stream, prop,
                  optimizer_init_state, optimizer_query_at_params, optimizer_step)
}

thread_local! {
    static HYPERPARAMS: std::cell::RefCell<Option<Hyperparameters>> = std::cell::RefCell::new(None);
}

fn optimizer_init_state(
    _seed: [u8; 32], param_sizes: &[usize],
    stream: Arc<CudaStream>, _module: Arc<CudaModule>, _prop: &cudaDeviceProp,
) -> Result<Box<dyn OptimizerStateTrait>> {
    let hp = HYPERPARAMS.with(|h| h.borrow().clone()).unwrap_or_default();
    let mut m = Vec::with_capacity(param_sizes.len());
    let mut h = Vec::with_capacity(param_sizes.len());
    for &n in param_sizes {
        m.push(stream.alloc_zeros::<f32>(n)?);
        h.push(stream.alloc_zeros::<f32>(n)?);
    }
    Ok(Box::new(OptimizerState { m, h, hp }))
}

fn optimizer_query_at_params(
    _: &dyn OptimizerStateTrait, _: &[CudaSlice<f32>], _: usize,
    _: Option<f32>, _: Option<f32>,
    _: Arc<CudaStream>, _: Arc<CudaModule>, _: &cudaDeviceProp,
) -> Result<Option<Vec<CudaSlice<f32>>>> { Ok(None) }

fn optimizer_step(
    optimizer_state: &mut dyn OptimizerStateTrait,
    model_params: &[CudaSlice<f32>], gradients: &[CudaSlice<f32>],
    _: usize, _: Option<f32>, _: Option<f32>,
    stream: Arc<CudaStream>, module: Arc<CudaModule>, _: &cudaDeviceProp,
) -> Result<Vec<CudaSlice<f32>>> {
    let state = optimizer_state.as_any_mut().downcast_mut::<OptimizerState>()
        .ok_or_else(|| anyhow!("downcast failed"))?;
    if model_params.len() != gradients.len() ||
       model_params.len() != state.m.len() ||
       model_params.len() != state.h.len() {
        return Err(anyhow!("shape mismatch"));
    }
    let kernel = module.load_function("sophia_g_step")?;
    let mut updates: Vec<CudaSlice<f32>> = Vec::with_capacity(model_params.len());
    for (i, theta) in model_params.iter().enumerate() {
        let grad = &gradients[i];
        let m = &mut state.m[i];
        let h = &mut state.h[i];
        let n = theta.len();
        let mut update = stream.alloc_zeros::<f32>(n)?;
        let grid_dim = (n as u32 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        let cfg = LaunchConfig {
            grid_dim: (grid_dim, 1, 1),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            stream.launch_builder(&kernel)
                .arg(&mut update).arg(m).arg(h).arg(theta).arg(grad)
                .arg(&state.hp.lr).arg(&state.hp.beta1).arg(&state.hp.beta2)
                .arg(&state.hp.rho).arg(&state.hp.epsilon).arg(&state.hp.weight_decay)
                .arg(&(n as i32))
                .launch(cfg)?;
        }
        updates.push(update);
    }
    Ok(updates)
}
