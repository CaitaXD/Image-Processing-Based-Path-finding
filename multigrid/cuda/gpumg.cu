#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

__device__ __forceinline__ float mg_stencil(
    const float* c0, const float* c1, const float* c2,
    const float* c3, const float* c4, const float* c5,
    const float* c6, const float* c7, const float* c8,
    int cstep,
    const float* x, int xstep,
    int xpos, int ypos, int w, int h)
{
    int i = ypos * cstep + xpos;
    int xi = ypos * xstep + xpos;
    float value = c4[i] * x[xi];
    if (ypos > 0) {
        if (xpos > 0) value += c0[i] * x[xi - xstep - 1];
        value += c1[i] * x[xi - xstep];
        if (xpos + 1 < w) value += c2[i] * x[xi - xstep + 1];
    }
    if (xpos > 0) value += c3[i] * x[xi - 1];
    if (xpos + 1 < w) value += c5[i] * x[xi + 1];
    if (ypos + 1 < h) {
        if (xpos > 0) value += c6[i] * x[xi + xstep - 1];
        value += c7[i] * x[xi + xstep];
        if (xpos + 1 < w) value += c8[i] * x[xi + xstep + 1];
    }
    return value;
}

__device__ __forceinline__ void block_reduce_sum(float value, float* result) {
    const unsigned mask = 0xffffffffu;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(mask, value, offset);
    }
    __shared__ float warp_sums[8];
    if (lane == 0) warp_sums[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < 8 ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(mask, value, offset);
        }
        if (lane == 0) atomicAdd(result, value);
    }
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
    x[i] += omega * inv_diag[ypos * istep + xpos] * residual;
}

extern "C" void gpumg_apply(
    const float* c0, const float* c1, const float* c2,
    const float* c3, const float* c4, const float* c5,
    const float* c6, const float* c7, const float* c8,
    int cstep,
    const float* x, int xstep,
    float* out, int ostep,
    int w, int h, cudaStream_t stream)
{
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_apply_kernel<<<grid, block, 0, stream>>>(
        c0, c1, c2, c3, c4, c5, c6, c7, c8, cstep,
        x, xstep, out, ostep, w, h);
}

__global__ void gpumg_residual_dot_kernel(
    const float* c0, const float* c1, const float* c2,
    const float* c3, const float* c4, const float* c5,
    const float* c6, const float* c7, const float* c8,
    int cstep,
    const float* x, int xstep,
    const float* b, int bstep,
    float* r, int rstep,
    float* result,
    int w, int h)
{
    int xpos = blockIdx.x * blockDim.x + threadIdx.x;
    int ypos = blockIdx.y * blockDim.y + threadIdx.y;
    float value = 0.0f;
    if (xpos < w && ypos < h) {
        float ax = mg_stencil(c0, c1, c2, c3, c4, c5, c6, c7, c8,
                              cstep, x, xstep, xpos, ypos, w, h);
        float bv = b[ypos * bstep + xpos];
        r[ypos * rstep + xpos] = bv - ax;
        value = bv * bv;
    }
    block_reduce_sum(value, result);
}

extern "C" void gpumg_residual(
    const float* c0, const float* c1, const float* c2,
    const float* c3, const float* c4, const float* c5,
    const float* c6, const float* c7, const float* c8,
    int cstep,
    const float* x, int xstep,
    const float* b, int bstep,
    float* r, int rstep,
    int w, int h, cudaStream_t stream)
{
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_residual_kernel<<<grid, block, 0, stream>>>(
        c0, c1, c2, c3, c4, c5, c6, c7, c8, cstep,
        x, xstep, b, bstep, r, rstep, w, h);
}

extern "C" void gpumg_residual_dot(
    const float* c0, const float* c1, const float* c2,
    const float* c3, const float* c4, const float* c5,
    const float* c6, const float* c7, const float* c8,
    int cstep,
    const float* x, int xstep,
    const float* b, int bstep,
    float* r, int rstep,
    float* result, int offset,
    int w, int h, cudaStream_t stream)
{
    float* dst = result + offset;
    cudaMemsetAsync(dst, 0, sizeof(float), stream);
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_residual_dot_kernel<<<grid, block, 0, stream>>>(
        c0, c1, c2, c3, c4, c5, c6, c7, c8, cstep,
        x, xstep, b, bstep, r, rstep, dst, w, h);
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
    int w, int h, float omega, int sweeps, cudaStream_t stream)
{
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    for (int s = 0; s < sweeps; ++s) {
        gpumg_smooth_kernel<<<grid, block, 0, stream>>>(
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
    int fw, int fh, int cw, int ch, cudaStream_t stream)
{
    dim3 block(16, 16);
    dim3 grid((cw + block.x - 1) / block.x, (ch + block.y - 1) / block.y);
    gpumg_restrict_kernel<<<grid, block, 0, stream>>>(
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
    int fw, int fh, int cw, int ch, cudaStream_t stream)
{
    dim3 block(16, 16);
    dim3 grid((fw + block.x - 1) / block.x, (fh + block.y - 1) / block.y);
    gpumg_prolong_kernel<<<grid, block, 0, stream>>>(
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
    int w, int h, float omega, int sweeps, cudaStream_t stream)
{
    int total = w * h;
    if (total > 256) return;
    gpumg_coarse_smooth_kernel<<<1, total, 0, stream>>>(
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
    int xpos = blockIdx.x * blockDim.x + threadIdx.x;
    int ypos = blockIdx.y * blockDim.y + threadIdx.y;
    float value = 0.0f;
    if (xpos < w && ypos < h) {
        value = a[ypos * astep + xpos] * b[ypos * bstep + xpos];
    }
    block_reduce_sum(value, result);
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
                                 int w, int h, cudaStream_t stream) {
    float* dst = result + offset;
    cudaMemsetAsync(dst, 0, sizeof(float), stream);
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_dot_kernel<<<grid, block, 0, stream>>>(a, astep, b, bstep, dst, w, h);
}

__global__ void gpumg_apply_dot_kernel(
    const float* c0, const float* c1, const float* c2,
    const float* c3, const float* c4, const float* c5,
    const float* c6, const float* c7, const float* c8,
    int cstep,
    const float* x, int xstep,
    float* out, int ostep,
    float* result,
    int w, int h)
{
    int xpos = blockIdx.x * blockDim.x + threadIdx.x;
    int ypos = blockIdx.y * blockDim.y + threadIdx.y;
    float value = 0.0f;
    if (xpos < w && ypos < h) {
        float ax = mg_stencil(c0, c1, c2, c3, c4, c5, c6, c7, c8,
                              cstep, x, xstep, xpos, ypos, w, h);
        out[ypos * ostep + xpos] = ax;
        value = x[ypos * xstep + xpos] * ax;
    }
    block_reduce_sum(value, result);
}

extern "C" void gpumg_apply_dot(
    const float* c0, const float* c1, const float* c2,
    const float* c3, const float* c4, const float* c5,
    const float* c6, const float* c7, const float* c8,
    int cstep,
    const float* x, int xstep,
    float* out, int ostep,
    float* result, int offset,
    int w, int h, cudaStream_t stream)
{
    float* dst = result + offset;
    cudaMemsetAsync(dst, 0, sizeof(float), stream);
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_apply_dot_kernel<<<grid, block, 0, stream>>>(
        c0, c1, c2, c3, c4, c5, c6, c7, c8, cstep,
        x, xstep, out, ostep, dst, w, h);
}

__global__ void gpumg_conjugate_gradient_update_vr_kernel(float* v, int vstep,
                                          float* r, int rstep,
                                          const float* p, int pstep,
                                          const float* q, int qstep,
                                          float* scalars, const int* control,
                                          float* workspace, int wstep,
                                          int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int i = y * vstep + x;
    workspace[y * wstep + x] = 0.0f;
    if (control[0]) return;
    float alpha = scalars[2] / scalars[3];
    if (x == 0 && y == 0) scalars[5] = alpha;
    v[i] += alpha * p[y * pstep + x];
    r[y * rstep + x] -= alpha * q[y * qstep + x];
}

extern "C" void gpumg_conjugate_gradient_update_vr(float* v, int vstep,
                                   float* r, int rstep,
                                   const float* p, int pstep,
                                   const float* q, int qstep,
                                   float* scalars, const int* control,
                                   float* workspace, int wstep,
                                   int w, int h, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_conjugate_gradient_update_vr_kernel<<<grid, block, 0, stream>>>(
        v, vstep, r, rstep, p, pstep, q, qstep, scalars, control,
        workspace, wstep, w, h);
}

__global__ void gpumg_conjugate_gradient_update_p_kernel(float* p, int pstep,
                                         const float* z, int zstep,
                                         float* scalars, const int* control,
                                         int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h || control[0]) return;
    int i = y * pstep + x;
    float beta = scalars[4] / scalars[2];
    if (x == 0 && y == 0) scalars[6] = beta;
    p[i] = beta * p[i] + z[y * zstep + x];
}

extern "C" void gpumg_conjugate_gradient_update_p(float* p, int pstep,
                                  const float* z, int zstep,
                                  float* scalars, const int* control,
                                  int w, int h, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_conjugate_gradient_update_p_kernel<<<grid, block, 0, stream>>>(p, pstep, z, zstep, scalars, control, w, h);
    cudaMemcpyAsync(scalars + 2, scalars + 4, sizeof(float), cudaMemcpyDeviceToDevice, stream);
}

__global__ void gpumg_conjugate_gradient_check_kernel(const float* scalars, int* control, float tol) {
    if (threadIdx.x == 0 && blockIdx.x == 0)
        control[0] = scalars[1] <= tol * tol * scalars[0] ? 1 : 0;
}

__global__ void gpumg_conjugate_gradient_init_kernel(float* x, int xstep,
                                                     float* z, int zstep,
                                                     const float* scalars, int* control,
                                                     int* iteration, float tol, int w, int h) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= w || row >= h) return;
    float bnorm_sq = scalars[0];
    bool zero_rhs = bnorm_sq == 0.0f;
    if (zero_rhs) x[row * xstep + col] = 0.0f;
    z[row * zstep + col] = 0.0f;
    if (col == 0 && row == 0) {
        control[0] = (zero_rhs || scalars[1] <= tol * tol * bnorm_sq) ? 1 : 0;
        iteration[0] = 0;
    }
}

extern "C" void gpumg_conjugate_gradient_init(float* x, int xstep, float* z, int zstep,
                                               const float* scalars, int* control, int* iteration,
                                               float tol, int w, int h, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_conjugate_gradient_init_kernel<<<grid, block, 0, stream>>>(
        x, xstep, z, zstep, scalars, control, iteration, tol, w, h);
}

extern "C" void gpumg_conjugate_gradient_check(const float* scalars, int* control, float tol, cudaStream_t stream) {
    gpumg_conjugate_gradient_check_kernel<<<1, 1, 0, stream>>>(scalars, control, tol);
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

__global__ void gpumg_copy_dot_kernel(const float* src, int sstep,
                                      float* dst, int dstep,
                                      const float* other, int ostep,
                                      float* result, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    float value = 0.0f;
    if (x < w && y < h) {
        float v = src[y * sstep + x];
        dst[y * dstep + x] = v;
        value = v * other[y * ostep + x];
    }
    block_reduce_sum(value, result);
}

__global__ void gpumg_copy_kernel(const float* src, int sstep,
                                  float* dst, int dstep, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    dst[y * dstep + x] = src[y * sstep + x];
}

extern "C" void gpumg_copy(const float* src, int sstep,
                           float* dst, int dstep,
                           int w, int h, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_copy_kernel<<<grid, block, 0, stream>>>(src, sstep, dst, dstep, w, h);
}

__global__ void gpumg_fill_kernel(float* dst, int dstep, float value, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    dst[y * dstep + x] = value;
}

extern "C" void gpumg_copy_dot(const float* src, int sstep,
                               float* dst, int dstep,
                               const float* other, int ostep,
                               float* result, int offset,
                               int w, int h, cudaStream_t stream) {
    float* result_dst = result + offset;
    cudaMemsetAsync(result_dst, 0, sizeof(float), stream);
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_copy_dot_kernel<<<grid, block, 0, stream>>>(
        src, sstep, dst, dstep, other, ostep, result_dst, w, h);
}

extern "C" void gpumg_fill(float* dst, int dstep, float value,
                           int w, int h, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    gpumg_fill_kernel<<<grid, block, 0, stream>>>(dst, dstep, value, w, h);
}

extern "C" void* gpumg_stream_create() {
    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    return stream;
}

extern "C" void gpumg_stream_destroy(void* stream) {
    cudaDeviceSynchronize();
    if (stream) cudaStreamDestroy((cudaStream_t)stream);
}

extern "C" void gpumg_capture_begin(void* stream) {
    cudaDeviceSynchronize();
    cudaStreamBeginCapture((cudaStream_t)stream, cudaStreamCaptureModeRelaxed);
}

extern "C" void* gpumg_capture_end(void* stream) {
    cudaGraph_t graph = nullptr;
    cudaStreamEndCapture((cudaStream_t)stream, &graph);
    return graph;
}

extern "C" void* gpumg_graph_instantiate(void* graph) {
    cudaGraphExec_t exec = nullptr;
    if (graph) cudaGraphInstantiate(&exec, (cudaGraph_t)graph, nullptr, nullptr, 0);
    return exec;
}

extern "C" void gpumg_graph_launch(void* exec) {
    if (exec) cudaGraphLaunch((cudaGraphExec_t)exec, 0);
}

extern "C" void gpumg_graph_destroy(void* exec, void* graph) {
    cudaDeviceSynchronize();
    if (exec) cudaGraphExecDestroy((cudaGraphExec_t)exec);
    if (graph) cudaGraphDestroy((cudaGraph_t)graph);
}

static void gpumg_require(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "gpumg: %s failed: %s\n", operation, cudaGetErrorString(error));
        std::abort();
    }
}

struct GPUMGConditionalGraph {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaGraphConditionalHandle handle;
    cudaGraph_t body;
    cudaGraphNode_t entry;
    cudaGraphNode_t exit;
};

__global__ void gpumg_conditional_check_kernel(const float* scalars,
                                               int* iteration,
                                               int* control,
                                               int max_iter,
                                               float tol,
                                               cudaGraphConditionalHandle handle) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        bool done = scalars[1] <= tol * tol * scalars[0];
        control[0] = done ? 1 : 0;
        int it = ++iteration[0];
        cudaGraphSetConditional(handle, (!done && it < max_iter) ? 1 : 0);
    }
}

__global__ void gpumg_conditional_reset_kernel(cudaGraphConditionalHandle handle, const int* control) {
    if (threadIdx.x == 0 && blockIdx.x == 0)
        cudaGraphSetConditional(handle, (!control || !control[0]) ? 1 : 0);
}

extern "C" void* gpumg_conditional_create(const int* control) {
    GPUMGConditionalGraph* g = new GPUMGConditionalGraph();
    g->graph = nullptr; g->exec = nullptr; g->body = nullptr;
    g->entry = nullptr; g->exit = nullptr;
    gpumg_require(cudaGraphCreate(&g->graph, 0), "cudaGraphCreate");
    gpumg_require(cudaGraphConditionalHandleCreate(&g->handle, g->graph, 1,
                                                    cudaGraphCondAssignDefault),
                  "cudaGraphConditionalHandleCreate");
    cudaGraphNode_t node;
    cudaGraphNodeParams params = {cudaGraphNodeTypeConditional};
    params.conditional.handle = g->handle;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    gpumg_require(cudaGraphAddNode(&node, g->graph, nullptr, nullptr, 0, &params),
                  "cudaGraphAddNode(conditional)");
    g->body = params.conditional.phGraph_out[0];
    g->exit = node;

    cudaKernelNodeParamsV2 kernelParams = {};
    kernelParams.func = (void*)gpumg_conditional_reset_kernel;
    kernelParams.gridDim = dim3(1, 1, 1);
    kernelParams.blockDim = dim3(1, 1, 1);
    kernelParams.sharedMemBytes = 0;
    void* args[] = { &g->handle, &control };
    kernelParams.kernelParams = args;
    cudaGraphNodeParams resetParams = {cudaGraphNodeTypeKernel};
    resetParams.kernel = kernelParams;
    cudaGraphNode_t resetNode;
    gpumg_require(cudaGraphAddNode(&resetNode, g->graph, nullptr, nullptr, 0, &resetParams),
                  "cudaGraphAddNode(conditional reset)");
    gpumg_require(cudaGraphAddDependencies(g->graph, &resetNode, &node, nullptr, 1),
                  "cudaGraphAddDependencies(conditional reset)");
    g->entry = resetNode;
    return g;
}

extern "C" void* gpumg_conditional_capture_begin(void* obj) {
    GPUMGConditionalGraph* g = (GPUMGConditionalGraph*)obj;
    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    cudaDeviceSynchronize();
    cudaStreamBeginCaptureToGraph(stream, g->body, nullptr, nullptr, 0,
                                  cudaStreamCaptureModeRelaxed);
    return stream;
}

extern "C" void gpumg_conditional_capture_end(void* obj, void* stream) {
    GPUMGConditionalGraph* g = (GPUMGConditionalGraph*)obj;
    cudaStreamEndCapture((cudaStream_t)stream, nullptr);
    cudaStreamDestroy((cudaStream_t)stream);
    gpumg_require(cudaGraphInstantiate(&g->exec, g->graph, nullptr, nullptr, 0),
                  "cudaGraphInstantiate(conditional)");
}

extern "C" void gpumg_conditional_check(const float* scalars, int* iteration,
                                        int* control, int max_iter, float tol,
                                        void* obj, void* stream) {
    GPUMGConditionalGraph* g = (GPUMGConditionalGraph*)obj;
    gpumg_conditional_check_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(
        scalars, iteration, control, max_iter, tol, g->handle);
}

extern "C" void gpumg_conditional_launch(void* obj) {
    GPUMGConditionalGraph* g = (GPUMGConditionalGraph*)obj;
    if (g && g->exec) cudaGraphLaunch(g->exec, 0);
}

extern "C" void gpumg_conditional_destroy(void* obj) {
    GPUMGConditionalGraph* g = (GPUMGConditionalGraph*)obj;
    if (!g) return;
    cudaDeviceSynchronize();
    if (g->exec) cudaGraphExecDestroy(g->exec);
    if (g->graph) cudaGraphDestroy(g->graph);
    delete g;
}

extern "C" void gpumg_conditional_add_before(void* obj, void* childGraph) {
    GPUMGConditionalGraph* g = (GPUMGConditionalGraph*)obj;
    cudaGraphNode_t node;
    cudaGraphNodeParams params = {cudaGraphNodeTypeGraph};
    params.graph.graph = (cudaGraph_t)childGraph;
    gpumg_require(cudaGraphAddNode(&node, g->graph, nullptr, nullptr, 0, &params),
                  "cudaGraphAddNode(frame prefix)");
    gpumg_require(cudaGraphAddDependencies(g->graph, &node, &g->entry, nullptr, 1),
                  "cudaGraphAddDependencies(frame prefix)");
    g->entry = node;
}

extern "C" void gpumg_conditional_add_after(void* obj, void* childGraph) {
    GPUMGConditionalGraph* g = (GPUMGConditionalGraph*)obj;
    cudaGraphNode_t node;
    cudaGraphNodeParams params = {cudaGraphNodeTypeGraph};
    params.graph.graph = (cudaGraph_t)childGraph;
    gpumg_require(cudaGraphAddNode(&node, g->graph, &g->exit, nullptr, 1, &params),
                  "cudaGraphAddNode(frame suffix)");
    g->exit = node;
}

extern "C" void gpumg_conditional_reinstantiate(void* obj) {
    GPUMGConditionalGraph* g = (GPUMGConditionalGraph*)obj;
    if (g->exec) {
        gpumg_require(cudaGraphExecDestroy(g->exec), "cudaGraphExecDestroy(frame)");
        g->exec = nullptr;
    }
    gpumg_require(cudaGraphInstantiate(&g->exec, g->graph, nullptr, nullptr, 0),
                  "cudaGraphInstantiate(frame)");
}
