// Each 256-thread block sums one (time, Q) and a contiguous range of atoms.
// Adapted from MD-NS. Apply probe weights after the species FFT.
__device__ __forceinline__ void sum_density(
    const double *xyz, const int *hkl, int n,
    int begin, int end, double2 *out)
{
    const int q = blockIdx.x;
    const int t = blockIdx.y;
    const double *x = xyz + (long long)t * 3 * n;
    const int h = hkl[3 * q], k = hkl[3 * q + 1], l = hkl[3 * q + 2];
    double re = 0, im = 0;
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
        double c, s;
        sincospi(2.0 * (h * x[i] + k * x[n + i] + l * x[2 * n + i]), &s, &c);
        re += c;
        im += s;
    }

    // Reduce within each warp, then combine the eight partial sums in order.
    __shared__ double2 partial[8];
    for (int d = 16; d; d >>= 1) {
        re += __shfl_down_sync(0xffffffff, re, d);
        im += __shfl_down_sync(0xffffffff, im, d);
    }
    if ((threadIdx.x & 31) == 0)
        partial[threadIdx.x / 32] = make_double2(re, im);
    __syncthreads();
    if (threadIdx.x == 0) {
        double2 sum = partial[0];
        for (int i = 1; i < 8; ++i) {
            sum.x += partial[i].x;
            sum.y += partial[i].y;
        }
        *out = sum;
    }
}

// The caller groups atoms by element once per batch. No atom is visited
// twice for the same Q, even when all element pairs are requested.
extern "C" __global__ void element_amplitude(
    const double *xyz, const int *offsets, const int *hkl,
    int n, int nq, double2 *out)
{
    const int species = blockIdx.z;
    const long long row = (long long)blockIdx.y * gridDim.z + species;
    sum_density(xyz, hkl, n, offsets[species],
                offsets[species + 1], out + row * nq + blockIdx.x);
}
