__device__ __forceinline__ float rademacher(unsigned int cycle_seed, int idx) {
    unsigned int x = cycle_seed * 2654435761u ^ ((unsigned int)idx * 40503u);
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return (x & 1u) ? 1.0f : -1.0f;
}

extern "C" __global__ void perturb_params_rademacher(
    float* __restrict__ out_perturbed,
    const float* __restrict__ theta,
    const float eps_hvp, const float sign,
    const unsigned int cycle_seed, const int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = rademacher(cycle_seed, i);
    out_perturbed[i] = theta[i] + sign * eps_hvp * v;
}

extern "C" __global__ void capture_grad(
    float* __restrict__ dst, const float* __restrict__ grad, const int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = grad[i];
}

extern "C" __global__ void hvp_update_h(
    float* __restrict__ h,
    const float* __restrict__ grad_plus, const float* __restrict__ grad_minus,
    const float eps_hvp, const float beta_h,
    const unsigned int cycle_seed, const int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = rademacher(cycle_seed, i);
    const float h_est_raw = (grad_plus[i] - grad_minus[i]) / (2.0f * eps_hvp) * v;
    float h_est = fminf(100.0f, fmaxf(-100.0f, h_est_raw));
    if (isnan(h_est) || isinf(h_est)) h_est = 0.0f;
    h_est = fabsf(h_est);
    h[i] = beta_h * h[i] + (1.0f - beta_h) * h_est;
}

extern "C" __global__ void sophia_h_step(
    float* __restrict__ update, float* __restrict__ m, float* __restrict__ h,
    const float* __restrict__ theta, const float* __restrict__ grad,
    const float lr, const float beta1, const float beta2,
    const float rho, const float epsilon, const float weight_decay, const int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gi = grad[i]; const float ti = theta[i];
    const float mi = m[i]; const float hi = h[i];
    const float m_new = beta1 * mi + (1.0f - beta1) * gi;
    m[i] = m_new;
    const float denom = fmaxf(hi, epsilon);
    const float precond = m_new / denom;
    float clipped = fminf(rho, fmaxf(-rho, precond));
    if (isnan(clipped) || isinf(clipped)) clipped = 0.0f;
    update[i] = lr * (clipped + weight_decay * ti);
}
