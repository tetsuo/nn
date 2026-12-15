#include "nn_mlx.h"
#include "mlx_reduce.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>

/* One SIMD group per (segment, query token), four components per lane.
 * Decode only in registers. Two-word scales preserve the rounding of a
 * normalized component; balanced dots matter when maxima repeat across
 * many query rows. Scratch is one maximum per pair, not a dot matrix. */
#define METAL(...) #__VA_ARGS__
// clang-format off
static const char *source = METAL(
    uint lane = thread_index_in_simdgroup;
    uint token = thread_position_in_grid.y;
    uint doc = thread_position_in_grid.z;
    uint qi = token * 128 + lane * 4;
    float4 q = float4(query[qi], query[qi+1], query[qi+2], query[qi+3]);
    float best = -INFINITY;
    for (int r = offsets[doc]; r < offsets[doc+1]; ++r) {
        ulong i = ulong(r) * STRIDE + lane * (STRIDE / 32);
        uint4 bytes;
        if (STRIDE == 128) {
            bytes = uint4(codes[i], codes[i+1], codes[i+2], codes[i+3]);
        } else {
            uint a = codes[i], b = codes[i+1];
            bytes = uint4(a & 15, a >> 4, b & 15, b >> 4);
        }
        uint sign = STRIDE == 128 ? 128u : 8u;
        float4 v = float4(int4(bytes ^ sign) - int(sign));
        float hi = factors[2*r], lo = factors[2*r+1];
        v = fma(v, float4(hi), v * lo);
        fp32_pair acc = {0, 0};
        for (int j = 0; j < 4; ++j)
            acc = pair_dot_step(acc, q[j], v[j], 0);
        acc = pair_reduce(acc, lane);
        best = max(best, acc.hi + acc.lo);
    }
    if (!lane)
        maxima[doc * query_shape[0] + token] = best;
);
// clang-format on
#undef METAL

struct nn_mlx_packed_maxsim {
    mlx_fast_metal_kernel kernel;
    mlx_array codes, factors, offsets;
    int docs, stride;
};

void nn_mlx_packed_maxsim_free(nn_mlx_packed_maxsim_t *p) {
    if (!p)
        return;
    if (p->kernel.ctx)
        mlx_fast_metal_kernel_free(p->kernel);
    mlx_array_free(p->codes);
    mlx_array_free(p->factors);
    mlx_array_free(p->offsets);
    free(p);
}

nn_mlx_packed_maxsim_t *nn_mlx_packed_maxsim_new(
    const uint8_t *codes, size_t n_bytes, int bits, const double *scales, int rows,
    const int *offsets, int documents) {
    if (!codes || !scales || !offsets || (bits != 4 && bits != 8) ||
        rows <= 0 || rows > INT_MAX / 2 || documents <= 0 || documents > rows ||
        n_bytes != (size_t)rows * (16 * bits) || offsets[0] || offsets[documents] != rows)
        return NULL;
    for (int i = 0; i < documents; ++i)
        if (offsets[i] >= offsets[i + 1])
            return NULL;
    for (int i = 0; i < rows; ++i)
        if (!(scales[i] >= FLT_MIN && scales[i] <= FLT_MAX / 128))
            return NULL;
    nn_mlx_packed_maxsim_t *p = calloc(1, sizeof(*p));
    if (!p)
        return NULL;
    float *factors = malloc((size_t)rows * 2 * sizeof(float));
    if (!factors) {
        free(p);
        return NULL;
    }
    for (int i = 0; i < rows; ++i) {
        factors[2*i] = (float)scales[i];
        factors[2*i+1] = (float)(scales[i] - factors[2*i]);
    }
    p->docs = documents;
    p->stride = 16 * bits;
    p->factors = mlx_array_new_data(factors, (int[]){rows, 2}, 2, MLX_FLOAT32);
    free(factors);
    p->codes = mlx_array_new_data(codes, (int[]){rows, p->stride}, 2, MLX_UINT8);
    p->offsets = mlx_array_new_data(offsets, (int[]){documents + 1}, 1, MLX_INT32);
    const char *args[] = {"query", "codes", "factors", "offsets"}, *result[] = {"maxima"};
    mlx_vector_string input = mlx_vector_string_new_data(args, 4);
    mlx_vector_string output = mlx_vector_string_new_data(result, 1);
    if (input.ctx && output.ctx)
        p->kernel = mlx_fast_metal_kernel_new("nn_packed_maxsim", input, output, source,
                                               nn_mlx_reduce_source, true, false);
    mlx_vector_string_free(input);
    mlx_vector_string_free(output);
    if (!p->kernel.ctx || !p->codes.ctx || !p->factors.ctx || !p->offsets.ctx) {
        nn_mlx_packed_maxsim_free(p);
        return NULL;
    }
    return p;
}

int nn_mlx_packed_maxsim(nn_mlx_packed_maxsim_t *p, mlx_array query,
                          float *scores, size_t capacity, mlx_stream s) {
    if (!p || !s.ctx || !query.ctx || !scores || capacity < (size_t)p->docs ||
        mlx_array_dtype(query) != MLX_FLOAT32 || mlx_array_ndim(query) != 2 ||
        mlx_array_dim(query, 1) != 128)
        return -1;
    int tokens = mlx_array_dim(query, 0);
    if (tokens <= 0 || tokens > INT_MAX / 128 || tokens > INT_MAX / p->docs)
        return -1;
    mlx_array args[] = {query, p->codes, p->factors, p->offsets}, maxima = {0};
    mlx_vector_array inputs = mlx_vector_array_new_data(args, 4);
    mlx_vector_array outputs = mlx_vector_array_new();
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    int rc = !inputs.ctx || !outputs.ctx || !cfg.ctx ||
             mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "STRIDE", p->stride) ||
             mlx_fast_metal_kernel_config_add_output_arg(cfg, (int[]){p->docs, tokens}, 2, MLX_FLOAT32) ||
             mlx_fast_metal_kernel_config_set_grid(cfg, 32, tokens, p->docs) ||
             mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1) ||
             mlx_fast_metal_kernel_apply(&outputs, p->kernel, inputs, cfg, s) ||
             mlx_vector_array_get(&maxima, outputs, 0) || mlx_array_eval(maxima);
    const float *data = rc ? NULL : mlx_array_data_float32(maxima);
    if (data) {
        for (int i = 0; i < p->docs; ++i) {
            double sum = 0;
            for (int j = 0; j < tokens; ++j)
                sum += data[i * tokens + j];
            scores[i] = (float)sum;
        }
    }
    rc = data ? 0 : -1;
    mlx_array_free(maxima);
    mlx_fast_metal_kernel_config_free(cfg);
    mlx_vector_array_free(inputs);
    mlx_vector_array_free(outputs);
    return rc;
}
