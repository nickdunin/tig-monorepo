extern "C" __global__ void sophia_g_step(
    float* __restrict__ update, float* __restrict__ m, float* __restrict__ h,
    const float* __restrict__ theta, const float* __restrict__ grad,
    const float lr, const float beta1, const float beta2,
    const float rho, const float epsilon, const float weight_decay,
    const int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gi = grad[i]; const float mi = m[i]; const float hi = h[i]; const float ti = theta[i];
    const float m_new = beta1 * mi + (1.0f - beta1) * gi;
    const float h_new = beta2 * hi + (1.0f - beta2) * gi * gi;
    m[i] = m_new; h[i] = h_new;
    const float denom = fmaxf(h_new, epsilon);
    const float precond = m_new / denom;
    float clipped = fminf(rho, fmaxf(-rho, precond));
    if (isnan(clipped) || isinf(clipped)) clipped = 0.0f;
    update[i] = lr * (clipped + weight_decay * ti);
}
