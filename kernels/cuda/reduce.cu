extern "C" __global__ void reduce(const float* x, float* y) {
    __shared__ float buf[8];
    int t = threadIdx.x;
    buf[t] = x[t];
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (t < s) buf[t] += buf[t + s];
        __syncthreads();
    }
    if (t == 0) y[0] = buf[0];
}
