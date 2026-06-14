// Single-CTA vector add: y[i] = a[i] + b[i], one block of N threads.
extern "C" __global__ void vadd(const float* a, const float* b, float* y) {
    int i = threadIdx.x;
    y[i] = a[i] + b[i];
}
