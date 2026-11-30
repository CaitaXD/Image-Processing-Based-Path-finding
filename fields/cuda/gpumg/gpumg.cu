#include <cuda_runtime.h>

__device__ float mg_stencil(
    const float* c0, const float* c1, const float* c2,
    const float* c3, const float* c4, const float* c5,
    const float* c6, const float* c7, const float* c8,
    int cstep,
    const float* x, int xstep,
    int xpos, int ypos, int w, int h)
{
    int i = ypos * cstep + xpos;
    float value = c4[i] * x[ypos * xstep + xpos];
    int nx[8] = {xpos - 1, xpos,     xpos + 1, xpos - 1,
                 xpos + 1, xpos - 1, xpos,     xpos + 1};
    int ny[8] = {ypos - 1, ypos - 1, ypos - 1, ypos,
                 ypos,     ypos + 1, ypos + 1, ypos + 1};
    const float* coef[8] = {c0, c1, c2, c3, c5, c6, c7, c8};
    for (int k = 0; k < 8; ++k) {
        int xx = nx[k], yy = ny[k];
        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
        value += coef[k][i] * x[yy * xstep + xx];
    }
    return value;
}

__global__ void gpumg_apply_kernel(
    const float* c0, const float* c1, const float* c2,
    const float* c3, const float* c4, const float* c5,
    const float* c6, const float* c7, const float* c8,
    int cstep,
    const float* x, int xstep,
    float* out, int ostep,
    int w, int h)
{
    int xpos = blockIdx.x * blockDim.x + threadIdx.x;
    int ypos = blockIdx.y * blockDim.y + threadIdx.y;
    if (xpos >= w || ypos >= h) return;
    out[ypos * ostep + xpos] = mg_stencil(
        c0, c1, c2, c3, c4, c5, c6, c7, c8, cstep,
        x, xstep, xpos, ypos, w, h);
}

__global__ void gpumg_residual_kernel(
    const float* c0, const float* c1, const float* c2,
    const float* c3, const float* c4, const float* c5,
    const float* c6, const float* c7, const float* c8,
    int cstep,
    const float* x, int xstep,
    const float* b, int bstep,
    float* r, int rstep,
    int w, int h)
{
    int xpos = blockIdx.x * blockDim.x + threadIdx.x;
    int ypos = blockIdx.y * blockDim.y + threadIdx.y;
    if (xpos >= w || ypos >= h) return;
    float ax = mg_stencil(
        c0, c1, c2, c3, c4, c5, c6, c7, c8, cstep,
        x, xstep, xpos, ypos, w, h);
    r[ypos * rstep + xpos] = b[ypos * bstep + xpos] - ax;
}

__global__ void gpumg_smooth_kernel(
    const float* c0, const float* c1, const float* c2,
    const float* c3, const float* c4, const float* c5,
    const float* c6, const float* c7, const float* c8,
    int cstep,
    const float* inv_diag, int istep,
    float* x, int xstep,
    const float* b, int bstep,
    float* r, int rstep,
    int w, int h, float omega)
{
    int xpos = blockIdx.x * blockDim.x + threadIdx.x;
    int ypos = blockIdx.y * blockDim.y + threadIdx.y;
    if (xpos >= w || ypos >= h) return;
    int i = ypos * xstep + xpos;
    float ax = mg_stencil(
        c0, c1, c2, c3, c4, c5, c6, c7, c8, cstep,
        x, xstep, xpos, ypos, w, h);
    float residual = b[ypos * bstep + xpos] - ax;
    r[ypos * rstep + xpos] = residual;
    x[i] += omega * inv_diag[ypos * istep + xpos] * residual;
}

extern "C" void gpumg_apply(
    const float* c0, const float* c1, const float* c2,
    const float* c3, const float* c4, const float* c5,
    const float* c6, const float* c7, const float* c8,
    int cstep,
    const float* x, int xstep,
    float* out, int ostep,
    int w, int h)
{
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_apply_kernel<<<grid, block>>>(
        c0, c1, c2, c3, c4, c5, c6, c7, c8, cstep,
        x, xstep, out, ostep, w, h);
}

extern "C" void gpumg_residual(
    const float* c0, const float* c1, const float* c2,
    const float* c3, const float* c4, const float* c5,
    const float* c6, const float* c7, const float* c8,
    int cstep,
    const float* x, int xstep,
    const float* b, int bstep,
    float* r, int rstep,
    int w, int h)
{
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_residual_kernel<<<grid, block>>>(
        c0, c1, c2, c3, c4, c5, c6, c7, c8, cstep,
        x, xstep, b, bstep, r, rstep, w, h);
}

extern "C" void gpumg_smooth(
    const float* c0, const float* c1, const float* c2,
    const float* c3, const float* c4, const float* c5,
    const float* c6, const float* c7, const float* c8,
    int cstep,
    const float* inv_diag, int istep,
    float* x, int xstep,
    const float* b, int bstep,
    float* r, int rstep,
    int w, int h, float omega, int sweeps)
{
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    for (int s = 0; s < sweeps; ++s) {
        gpumg_smooth_kernel<<<grid, block>>>(
            c0, c1, c2, c3, c4, c5, c6, c7, c8, cstep,
            inv_diag, istep, x, xstep, b, bstep, r, rstep,
            w, h, omega);
    }
}

__global__ void gpumg_restrict_kernel(
    const float* fine_r, int frstep,
    float* coarse_b, int cbstep,
    float* coarse_x, int cxstep,
    int fw, int fh, int cw, int ch)
{
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= cw || cy >= ch) return;
    int fx = 2 * cx, fy = 2 * cy;
    float sum = 0.0f;
    if (fy < fh && fx < fw) sum += fine_r[fy * frstep + fx];
    if (fy < fh && fx + 1 < fw) sum += fine_r[fy * frstep + fx + 1];
    if (fy + 1 < fh && fx < fw) sum += fine_r[(fy + 1) * frstep + fx];
    if (fy + 1 < fh && fx + 1 < fw) sum += fine_r[(fy + 1) * frstep + fx + 1];
    int ci = cy * cbstep + cx;
    coarse_b[ci] = sum;
    coarse_x[cy * cxstep + cx] = 0.0f;
}

extern "C" void gpumg_restrict(
    const float* fine_r, int frstep,
    float* coarse_b, int cbstep,
    float* coarse_x, int cxstep,
    int fw, int fh, int cw, int ch)
{
    dim3 block(16, 16);
    dim3 grid((cw + block.x - 1) / block.x, (ch + block.y - 1) / block.y);
    gpumg_restrict_kernel<<<grid, block>>>(
        fine_r, frstep, coarse_b, cbstep, coarse_x, cxstep,
        fw, fh, cw, ch);
}

__global__ void gpumg_prolong_kernel(
    const float* coarse_x, int cxstep,
    const float* fine_active, int fastep,
    float* fine_x, int fxstep,
    int fw, int fh, int cw, int ch)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= fw || y >= fh) return;
    int cx = x / 2, cy = y / 2;
    float value = 0.0f;
    if (cx < cw && cy < ch) value = coarse_x[cy * cxstep + cx];
    int i = y * fxstep + x;
    fine_x[i] += fine_active[y * fastep + x] * value;
}

extern "C" void gpumg_prolong(
    const float* coarse_x, int cxstep,
    const float* fine_active, int fastep,
    float* fine_x, int fxstep,
    int fw, int fh, int cw, int ch)
{
    dim3 block(16, 16);
    dim3 grid((fw + block.x - 1) / block.x, (fh + block.y - 1) / block.y);
    gpumg_prolong_kernel<<<grid, block>>>(
        coarse_x, cxstep, fine_active, fastep, fine_x, fxstep,
        fw, fh, cw, ch);
}

__global__ void gpumg_coarse_smooth_kernel(
    const float* c0, const float* c1, const float* c2,
    const float* c3, const float* c4, const float* c5,
    const float* c6, const float* c7, const float* c8,
    int cstep,
    const float* inv_diag, int istep,
    float* x, int xstep,
    const float* b, int bstep,
    int w, int h, float omega, int sweeps)
{
    __shared__ float sx[256];
    __shared__ float sb[256];
    __shared__ float sinv[256];
    int tid = threadIdx.x;
    int total = w * h;
    if (tid >= total) return;
    int xpos = tid % w, ypos = tid / w;
    sx[tid] = x[ypos * xstep + xpos];
    sb[tid] = b[ypos * bstep + xpos];
    sinv[tid] = inv_diag[ypos * istep + xpos];
    __syncthreads();

    for (int s = 0; s < sweeps; ++s) {
        int i = ypos * cstep + xpos;
        float ax = c4[i] * sx[tid];
        int nx[8] = {xpos - 1, xpos,     xpos + 1, xpos - 1,
                     xpos + 1, xpos - 1, xpos,     xpos + 1};
        int ny[8] = {ypos - 1, ypos - 1, ypos - 1, ypos,
                     ypos,     ypos + 1, ypos + 1, ypos + 1};
        const float* coef[8] = {c0, c1, c2, c3, c5, c6, c7, c8};
        for (int k = 0; k < 8; ++k) {
            int xx = nx[k], yy = ny[k];
            if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
            ax += coef[k][i] * sx[yy * w + xx];
        }
        sx[tid] += omega * sinv[tid] * (sb[tid] - ax);
        __syncthreads();
    }
    x[ypos * xstep + xpos] = sx[tid];
}

extern "C" void gpumg_coarse_smooth(
    const float* c0, const float* c1, const float* c2,
    const float* c3, const float* c4, const float* c5,
    const float* c6, const float* c7, const float* c8,
    int cstep,
    const float* inv_diag, int istep,
    float* x, int xstep,
    const float* b, int bstep,
    int w, int h, float omega, int sweeps)
{
    int total = w * h;
    if (total > 256) return;
    gpumg_coarse_smooth_kernel<<<1, total>>>(
        c0, c1, c2, c3, c4, c5, c6, c7, c8, cstep,
        inv_diag, istep, x, xstep, b, bstep,
        w, h, omega, sweeps);
}

__global__ void gpumg_axpy_kernel(float* y, int ystep,
                                  const float* x, int xstep,
                                  float alpha, int w, int h)
{
    int xpos = blockIdx.x * blockDim.x + threadIdx.x;
    int ypos = blockIdx.y * blockDim.y + threadIdx.y;
    if (xpos >= w || ypos >= h) return;
    int i = ypos * ystep + xpos;
    y[i] += alpha * x[ypos * xstep + xpos];
}

extern "C" void gpumg_axpy(float* y, int ystep,
                           const float* x, int xstep,
                           float alpha, int w, int h)
{
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_axpy_kernel<<<grid, block>>>(y, ystep, x, xstep, alpha, w, h);
}

__global__ void gpumg_scale_add_kernel(float* y, int ystep,
                                       const float* x, int xstep,
                                       float beta, int w, int h)
{
    int xpos = blockIdx.x * blockDim.x + threadIdx.x;
    int ypos = blockIdx.y * blockDim.y + threadIdx.y;
    if (xpos >= w || ypos >= h) return;
    int i = ypos * ystep + xpos;
    y[i] = beta * y[i] + x[ypos * xstep + xpos];
}

extern "C" void gpumg_scale_add(float* y, int ystep,
                                const float* x, int xstep,
                                float beta, int w, int h)
{
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_scale_add_kernel<<<grid, block>>>(y, ystep, x, xstep, beta, w, h);
}

__global__ void gpumg_dot_kernel(
    const float* a, int astep,
    const float* b, int bstep,
    float* result,
    int w, int h)
{
    __shared__ float partial[256];
    int xpos = blockIdx.x * blockDim.x + threadIdx.x;
    int ypos = blockIdx.y * blockDim.y + threadIdx.y;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    float value = 0.0f;
    if (xpos < w && ypos < h) {
        value = a[ypos * astep + xpos] * b[ypos * bstep + xpos];
    }
    partial[tid] = value;
    __syncthreads();
    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) partial[tid] += partial[tid + offset];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(result, partial[0]);
}

extern "C" float gpumg_dot(
    const float* a, int astep,
    const float* b, int bstep,
    float* result,
    int w, int h)
{
    cudaMemsetAsync(result, 0, sizeof(float));
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_dot_kernel<<<grid, block>>>(a, astep, b, bstep, result, w, h);
    float host = 0.0f;
    cudaMemcpy(&host, result, sizeof(float), cudaMemcpyDeviceToHost);
    return host;
}

extern "C" void gpumg_dot_device(const float* a, int astep,
                                 const float* b, int bstep,
                                 float* result, int offset,
                                 int w, int h) {
    float* dst = result + offset;
    cudaMemsetAsync(dst, 0, sizeof(float));
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_dot_kernel<<<grid, block>>>(a, astep, b, bstep, dst, w, h);
}

__global__ void gpumg_cg_update_vr_kernel(float* v, int vstep,
                                          float* r, int rstep,
                                          const float* p, int pstep,
                                          const float* q, int qstep,
                                          float* scalars,
                                          int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int i = y * vstep + x;
    float alpha = scalars[2] / scalars[3];
    if (x == 0 && y == 0) scalars[5] = alpha;
    v[i] += alpha * p[y * pstep + x];
    r[y * rstep + x] -= alpha * q[y * qstep + x];
}

extern "C" void gpumg_cg_update_vr(float* v, int vstep,
                                   float* r, int rstep,
                                   const float* p, int pstep,
                                   const float* q, int qstep,
                                   float* scalars, int w, int h) {
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_cg_update_vr_kernel<<<grid, block>>>(
        v, vstep, r, rstep, p, pstep, q, qstep, scalars, w, h);
}

__global__ void gpumg_cg_update_p_kernel(float* p, int pstep,
                                         const float* z, int zstep,
                                         float* scalars,
                                         int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int i = y * pstep + x;
    float beta = scalars[4] / scalars[2];
    if (x == 0 && y == 0) scalars[6] = beta;
    p[i] = beta * p[i] + z[y * zstep + x];
}

extern "C" void gpumg_cg_update_p(float* p, int pstep,
                                  const float* z, int zstep,
                                  float* scalars, int w, int h) {
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_cg_update_p_kernel<<<grid, block>>>(p, pstep, z, zstep, scalars, w, h);
    cudaMemcpyAsync(scalars + 2, scalars + 4, sizeof(float), cudaMemcpyDeviceToDevice);
}

__global__ void gpumg_cg_check_kernel(const float* scalars, int* control, float tol) {
    if (threadIdx.x == 0 && blockIdx.x == 0)
        control[0] = scalars[1] <= tol * tol * scalars[0] ? 1 : 0;
}

extern "C" void gpumg_cg_check(const float* scalars, int* control, float tol) {
    gpumg_cg_check_kernel<<<1, 1>>>(scalars, control, tol);
}

extern "C" float gpumg_read_float(const float* values, int offset) {
    float host = 0.0f;
    cudaMemcpy(&host, values + offset, sizeof(float), cudaMemcpyDeviceToHost);
    return host;
}

extern "C" int gpumg_read_int(const int* value) {
    int host = 0;
    cudaMemcpy(&host, value, sizeof(int), cudaMemcpyDeviceToHost);
    return host;
}
