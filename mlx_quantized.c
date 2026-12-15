#include "nn_mlx.h"

#include <limits.h>
#include <stdlib.h>

struct nn_mlx_quantized {
    mlx_array codes, scales, biases;
    mlx_optional_int group, bits;
    int cols;
};

void nn_mlx_quantized_free(nn_mlx_quantized_t *q) {
    if (!q)
        return;
    mlx_array_free(q->codes);
    mlx_array_free(q->scales);
    mlx_array_free(q->biases);
    free(q);
}

size_t nn_mlx_quantized_nbytes(const nn_mlx_quantized_t *q) {
    return q ? mlx_array_nbytes(q->codes) + mlx_array_nbytes(q->scales) +
                   mlx_array_nbytes(q->biases) : 0;
}

static int valid_shape(int rows, int cols, int group, int bits) {
    /* MLX computes the packed trailing dimension as cols * bits / 32. */
    return rows > 0 && cols > 0 && (bits == 4 || bits == 8) &&
           (group == 32 || group == 64 || group == 128) && cols % group == 0 &&
           cols <= INT_MAX / bits && (size_t)rows <= SIZE_MAX / sizeof(float) / cols;
}

static nn_mlx_quantized_t *storage(int cols, int group_size, int bits) {
    nn_mlx_quantized_t *q = calloc(1, sizeof(*q));
    if (!q)
        return NULL;
    q->cols = cols;
    q->group = (mlx_optional_int){group_size, true};
    q->bits = (mlx_optional_int){bits, true};
    return q;
}

nn_mlx_quantized_t *nn_mlx_quantize(mlx_array w, int group_size, int bits, mlx_stream s) {
    if (!w.ctx || !s.ctx || mlx_array_dtype(w) != MLX_FLOAT32 || mlx_array_ndim(w) != 2 ||
        !valid_shape(mlx_array_dim(w, 0), mlx_array_dim(w, 1), group_size, bits))
        return NULL;
    nn_mlx_quantized_t *q = storage(mlx_array_dim(w, 1), group_size, bits);
    if (!q)
        return NULL;
    mlx_vector_array packed = mlx_vector_array_new();
    int failed = !packed.ctx ||
                 mlx_quantize(&packed, w, q->group, q->bits, "affine", (mlx_array){0}, s) ||
                 mlx_vector_array_size(packed) != 3 ||
                 mlx_vector_array_get(&q->codes, packed, 0) ||
                 mlx_vector_array_get(&q->scales, packed, 1) ||
                 mlx_vector_array_get(&q->biases, packed, 2) ||
                 mlx_eval(packed);
    mlx_vector_array_free(packed);
    if (failed) {
        nn_mlx_quantized_free(q);
        return NULL;
    }
    return q;
}

nn_mlx_quantized_t *nn_mlx_quantize_host(const void *data, size_t n_bytes, int rows, int cols,
                                         int group_size, int bits, mlx_stream s) {
    if (!data || !s.ctx || !valid_shape(rows, cols, group_size, bits) ||
        n_bytes != (size_t)rows * cols * sizeof(float))
        return NULL;

    /* Only the packed parts survive each iteration. Group boundaries are
     * within a row, so no scale depends on the choice of block size. */
    size_t stride = (size_t)cols * sizeof(float);
    int block = (int)((32u << 20) / stride);
    if (!block)
        block = 1;
    mlx_vector_array codes = mlx_vector_array_new(), scales = mlx_vector_array_new();
    mlx_vector_array biases = mlx_vector_array_new();
    nn_mlx_quantized_t *result = NULL;
    if (!codes.ctx || !scales.ctx || !biases.ctx)
        goto done;
    for (int first = 0; first < rows;) {
        int n = rows - first < block ? rows - first : block;
        mlx_array w = mlx_array_new_data((const uint8_t *)data + first * stride,
                                         (int[]){n, cols}, 2, MLX_FLOAT32);
        nn_mlx_quantized_t *part = nn_mlx_quantize(w, group_size, bits, s);
        mlx_array_free(w);
        if (!part)
            goto done;
        if (n == rows) {
            result = part;
            goto done;
        }
        int failed = mlx_vector_array_append_value(codes, part->codes) ||
                     mlx_vector_array_append_value(scales, part->scales) ||
                     mlx_vector_array_append_value(biases, part->biases);
        nn_mlx_quantized_free(part);
        if (failed)
            goto done;
        first += n;
    }
    result = storage(cols, group_size, bits);
    if (!result || mlx_concatenate_axis(&result->codes, codes, 0, s) ||
        mlx_concatenate_axis(&result->scales, scales, 0, s) ||
        mlx_concatenate_axis(&result->biases, biases, 0, s) ||
        mlx_array_eval(result->codes) || mlx_array_eval(result->scales) || mlx_array_eval(result->biases)) {
        nn_mlx_quantized_free(result);
        result = NULL;
    }
done:
    mlx_vector_array_free(codes);
    mlx_vector_array_free(scales);
    mlx_vector_array_free(biases);
    return result;
}

mlx_array nn_mlx_quantized_linear(mlx_array x, const nn_mlx_quantized_t *q, mlx_stream s) {
    mlx_array out = {0};
    if (!q || !s.ctx || !x.ctx || mlx_array_dtype(x) != MLX_FLOAT32 ||
        (mlx_array_ndim(x) != 2 && mlx_array_ndim(x) != 3) ||
        mlx_array_dim(x, -1) != q->cols || !mlx_array_size(x) ||
        mlx_array_size(x) / q->cols > SIZE_MAX / sizeof(float) / mlx_array_dim(q->codes, 0))
        return out;
    if (mlx_quantized_matmul(&out, x, q->codes, q->scales, q->biases, true,
                             q->group, q->bits, "affine", s)) {
        mlx_array_free(out);
        return (mlx_array){0};
    }
    return out;
}

mlx_array nn_mlx_quantized_take(mlx_array ids, const nn_mlx_quantized_t *q, mlx_stream s) {
    mlx_array out = {0}, codes = {0}, scales = {0}, biases = {0};
    if (!q || !s.ctx || !ids.ctx || mlx_array_dtype(ids) != MLX_INT32 ||
        (mlx_array_ndim(ids) != 1 && mlx_array_ndim(ids) != 2) || !mlx_array_size(ids) ||
        mlx_array_size(ids) > SIZE_MAX / sizeof(float) / q->cols)
        return out;
    int failed = mlx_take_axis(&codes, q->codes, ids, 0, s) ||
                 mlx_take_axis(&scales, q->scales, ids, 0, s) ||
                 mlx_take_axis(&biases, q->biases, ids, 0, s) ||
                 mlx_dequantize(&out, codes, scales, biases, q->group, q->bits, "affine",
                                (mlx_array){0}, (mlx_optional_dtype){MLX_FLOAT32, true}, s);
    mlx_array_free(codes);
    mlx_array_free(scales);
    mlx_array_free(biases);
    if (failed) {
        mlx_array_free(out);
        return (mlx_array){0};
    }
    return out;
}
