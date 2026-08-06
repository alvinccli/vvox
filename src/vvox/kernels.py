CUDA_KERNELS = r"""

__device__ inline float orient2d(float ax, float ay, float bx, float by, float cx, float cy) {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

__device__ inline bool edge_top_left(float ax, float ay, float bx, float by) {
    const float dy = by - ay;
    const float dx = bx - ax;
    return (dy > 0.0f) || (dy == 0.0f && dx < 0.0f);
}

__device__ inline bool edge_accept(float value, bool top_left) {
    const float eps = 1e-6f;
    return value > eps || (fabsf(value) <= eps && top_left);
}

__device__ inline bool point_in_triangle_half_open(
    float px,
    float py,
    float x0,
    float y0,
    float z0,
    float x1,
    float y1,
    float z1,
    float x2,
    float y2,
    float z2,
    float* z_hit
) {
    float area = orient2d(x0, y0, x1, y1, x2, y2);
    if (fabsf(area) < 1e-6f) {
        return false;
    }

    if (area < 0.0f) {
        float tx = x1;
        float ty = y1;
        float tz = z1;
        x1 = x2;
        y1 = y2;
        z1 = z2;
        x2 = tx;
        y2 = ty;
        z2 = tz;
        area = -area;
    }

    const float e0 = orient2d(x0, y0, x1, y1, px, py);
    const float e1 = orient2d(x1, y1, x2, y2, px, py);
    const float e2 = orient2d(x2, y2, x0, y0, px, py);
    if (
        !edge_accept(e0, edge_top_left(x0, y0, x1, y1)) ||
        !edge_accept(e1, edge_top_left(x1, y1, x2, y2)) ||
        !edge_accept(e2, edge_top_left(x2, y2, x0, y0))
    ) {
        return false;
    }

    const float w0 = orient2d(px, py, x1, y1, x2, y2) / area;
    const float w1 = orient2d(px, py, x2, y2, x0, y0) / area;
    const float w2 = 1.0f - w0 - w1;
    *z_hit = w0 * z0 + w1 * z1 + w2 * z2;
    return true;
}

__device__ inline bool z_interval_to_indices(float za, float zb, int nz, int* z_start, int* z_end) {
    const float eps = 1e-5f;
    if (za > zb) {
        float temp = za;
        za = zb;
        zb = temp;
    }

    int start = (int)ceilf(za - 0.5f - eps);
    int end = (int)floorf(zb - 0.5f + eps);
    if (end < 0 || start >= nz) {
        return false;
    }
    if (start < 0) {
        start = 0;
    }
    if (end >= nz) {
        end = nz - 1;
    }
    if (end < start) {
        return false;
    }
    *z_start = start;
    *z_end = end;
    return true;
}

extern "C" __global__ void emit_triangle_tiles(
    const int* tile_min_x,
    const int* tile_max_x,
    const int* tile_min_y,
    const int* tile_max_y,
    const int tile_grid_x,
    const long long* offsets,
    int* tile_ids,
    int* tri_ids,
    const int triangle_count
) {
    long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (; tid < triangle_count; tid += stride) {
        const int min_x = tile_min_x[tid];
        const int max_x = tile_max_x[tid];
        const int min_y = tile_min_y[tid];
        const int max_y = tile_max_y[tid];
        long long offset = offsets[tid];
        int local = 0;
        for (int ty = min_y; ty <= max_y; ++ty) {
            for (int tx = min_x; tx <= max_x; ++tx) {
                tile_ids[offset + local] = tx + tile_grid_x * ty;
                tri_ids[offset + local] = (int)tid;
                ++local;
            }
        }
    }
}

extern "C" __global__ void count_column_hits(
    const float* triangles,
    const int* sorted_tri_ids,
    const long long* tile_offsets,
    const int nx,
    const int* __restrict__ column_tile_ids,
    const float* __restrict__ column_offset_x,
    const float* __restrict__ column_offset_y,
    int* hit_counts,
    const int column_count
) {
    long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (; tid < column_count; tid += stride) {
        const int x = (int)(tid % nx);
        const int y = (int)(tid / nx);
        const int tile_id = column_tile_ids[tid];
        const long long begin = tile_offsets[tile_id];
        const long long end = tile_offsets[tile_id + 1];
        const float px = (float)x + 0.5f + column_offset_x[tid];
        const float py = (float)y + 0.5f + column_offset_y[tid];
        int count = 0;

        for (long long slot = begin; slot < end; ++slot) {
            const int tri_idx = sorted_tri_ids[slot];
            const int base = tri_idx * 9;
            float z_hit = 0.0f;
            if (point_in_triangle_half_open(
                px, py,
                triangles[base + 0], triangles[base + 1], triangles[base + 2],
                triangles[base + 3], triangles[base + 4], triangles[base + 5],
                triangles[base + 6], triangles[base + 7], triangles[base + 8],
                &z_hit
            )) {
                ++count;
            }
        }

        hit_counts[tid] = count;
    }
}

extern "C" __global__ void write_column_hits(
    const float* triangles,
    const int* sorted_tri_ids,
    const long long* tile_offsets,
    const int nx,
    const int* __restrict__ column_tile_ids,
    const float* __restrict__ column_offset_x,
    const float* __restrict__ column_offset_y,
    const long long* hit_offsets,
    float* z_hits,
    int* hit_columns,
    const int column_count
) {
    long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (; tid < column_count; tid += stride) {
        const int x = (int)(tid % nx);
        const int y = (int)(tid / nx);
        const int tile_id = column_tile_ids[tid];
        const long long begin = tile_offsets[tile_id];
        const long long end = tile_offsets[tile_id + 1];
        const float px = (float)x + 0.5f + column_offset_x[tid];
        const float py = (float)y + 0.5f + column_offset_y[tid];
        long long offset = hit_offsets[tid];

        for (long long slot = begin; slot < end; ++slot) {
            const int tri_idx = sorted_tri_ids[slot];
            const int base = tri_idx * 9;
            float z_hit = 0.0f;
            if (point_in_triangle_half_open(
                px, py,
                triangles[base + 0], triangles[base + 1], triangles[base + 2],
                triangles[base + 3], triangles[base + 4], triangles[base + 5],
                triangles[base + 6], triangles[base + 7], triangles[base + 8],
                &z_hit
            )) {
                z_hits[offset] = z_hit;
                hit_columns[offset] = (int)tid;
                ++offset;
            }
        }
    }
}

extern "C" __global__ void fill_dense(
    const float* sorted_hits,
    const long long* hit_offsets,
    const int nx,
    const int ny,
    const int nz,
    unsigned long long* dense_words,
    const int column_count
) {
    long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (; tid < column_count; tid += stride) {
        const int x = (int)(tid % nx);
        const int y = (int)(tid / nx);
        const long long begin = hit_offsets[tid];
        const long long end = hit_offsets[tid + 1];
        for (long long i = begin; i + 1 < end; i += 2) {
            int z_start = 0;
            int z_end = 0;
            if (!z_interval_to_indices(sorted_hits[i], sorted_hits[i + 1], nz, &z_start, &z_end)) {
                continue;
            }
            for (int z = z_start; z <= z_end; ++z) {
                const long long linear = x + (long long)nx * (y + (long long)ny * z);
                atomicOr(&dense_words[linear >> 6], 1ULL << (linear & 63));
            }
        }
    }
}

extern "C" __global__ void mark_active_bricks(
    const float* sorted_hits,
    const long long* hit_offsets,
    const int nx,
    const int ny,
    const int nz,
    const int brick_size,
    const int brick_nx,
    const int brick_ny,
    unsigned long long* active_brick_words,
    const int column_count
) {
    long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (; tid < column_count; tid += stride) {
        const int x = (int)(tid % nx);
        const int y = (int)(tid / nx);
        const int bx = x / brick_size;
        const int by = y / brick_size;
        const long long begin = hit_offsets[tid];
        const long long end = hit_offsets[tid + 1];
        for (long long i = begin; i + 1 < end; i += 2) {
            int z_start = 0;
            int z_end = 0;
            if (!z_interval_to_indices(sorted_hits[i], sorted_hits[i + 1], nz, &z_start, &z_end)) {
                continue;
            }
            const int bz0 = z_start / brick_size;
            const int bz1 = z_end / brick_size;
            for (int bz = bz0; bz <= bz1; ++bz) {
                const long long brick_linear = bx + (long long)brick_nx * (by + (long long)brick_ny * bz);
                atomicOr(&active_brick_words[brick_linear >> 6], 1ULL << (brick_linear & 63));
            }
        }
    }
}

extern "C" __global__ void fill_sparse_bricks(
    const float* sorted_hits,
    const long long* hit_offsets,
    const int nx,
    const int ny,
    const int nz,
    const int brick_size,
    const int brick_nx,
    const int brick_ny,
    const int* brick_index_map,
    unsigned long long* brick_words,
    const int column_count
) {
    long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (; tid < column_count; tid += stride) {
        const int x = (int)(tid % nx);
        const int y = (int)(tid / nx);
        const int bx = x / brick_size;
        const int by = y / brick_size;
        const int local_x = x & (brick_size - 1);
        const int local_y = y & (brick_size - 1);
        const long long begin = hit_offsets[tid];
        const long long end = hit_offsets[tid + 1];
        for (long long i = begin; i + 1 < end; i += 2) {
            int z_start = 0;
            int z_end = 0;
            if (!z_interval_to_indices(sorted_hits[i], sorted_hits[i + 1], nz, &z_start, &z_end)) {
                continue;
            }
            for (int z = z_start; z <= z_end; ++z) {
                const int bz = z / brick_size;
                const long long brick_linear = bx + (long long)brick_nx * (by + (long long)brick_ny * bz);
                const int brick_idx = brick_index_map[brick_linear];
                if (brick_idx < 0) {
                    continue;
                }
                const int local_z = z & (brick_size - 1);
                const int local_bit = local_x + brick_size * (local_y + brick_size * local_z);
                const int word_idx = local_bit >> 6;
                const int bit_idx = local_bit & 63;
                atomicOr(&brick_words[(long long)brick_idx * 8 + word_idx], 1ULL << bit_idx);
            }
        }
    }
}

// Voxelization semantics v2: signed winding with conservative uncertainty.

#define UNCERTAIN_PROJECTED_AREA (1u << 0)
#define UNCERTAIN_EDGE_FUNCTION (1u << 1)
#define UNCERTAIN_CROSSING_DEPTH (1u << 2)
#define UNCERTAIN_CROSSING_ORDER (1u << 3)
#define UNCERTAIN_COINCIDENT_CROSSING (1u << 4)
#define UNCERTAIN_WINDING_STATE (1u << 5)
#define UNCERTAIN_OUT_OF_RANGE (1u << 6)

__device__ inline bool on_degenerate_projection_v2(
    const float x0,
    const float y0,
    const float x1,
    const float y1,
    const float x2,
    const float y2,
    const float px,
    const float py,
    const float gamma
) {
    const float min_x = fminf(x0, fminf(x1, x2));
    const float max_x = fmaxf(x0, fmaxf(x1, x2));
    const float min_y = fminf(y0, fminf(y1, y2));
    const float max_y = fmaxf(y0, fmaxf(y1, y2));
    const float scale = fmaxf(
        fmaxf(fmaxf(fabsf(x0), fabsf(y0)), fmaxf(fabsf(x1), fabsf(y1))),
        fmaxf(fmaxf(fabsf(x2), fabsf(y2)), fmaxf(fmaxf(fabsf(px), fabsf(py)), 1.0f))
    );
    const float bound = gamma * scale * scale;
    if (px < min_x - bound || px > max_x + bound) {
        return false;
    }
    if (py < min_y - bound || py > max_y + bound) {
        return false;
    }
    float edge = 0.0f;
    float edge_scale = 0.0f;
    if (x0 != x1 || y0 != y1) {
        edge = orient2d(x0, y0, x1, y1, px, py);
        edge_scale = fabsf((x1 - x0) * (py - y0))
            + fabsf((y1 - y0) * (px - x0));
    } else if (x1 != x2 || y1 != y2) {
        edge = orient2d(x1, y1, x2, y2, px, py);
        edge_scale = fabsf((x2 - x1) * (py - y1))
            + fabsf((y2 - y1) * (px - x1));
    } else {
        return px == x0 && py == y0;
    }
    return fabsf(edge) <= gamma * edge_scale;
}

__device__ inline bool edge_accept_refined_v2(
    const float value,
    const float bound,
    const float ax,
    const float ay,
    const float bx,
    const float by,
    const float px,
    const float py
) {
    if (fabsf(value) > bound) {
        return value > 0.0f;
    }
    const double exact = ((double)bx - (double)ax) * ((double)py - (double)ay)
        - ((double)by - (double)ay) * ((double)px - (double)ax);
    return exact > 0.0 || (exact == 0.0 && edge_top_left(ax, ay, bx, by));
}

__device__ inline bool evaluate_crossing_v2(
    const float* triangle,
    const float px,
    const float py,
    float* depth,
    signed char* contribution,
    unsigned int* reason,
    float* depth_error
) {
    const float gamma8 = 4.768374e-7f;
    const float gamma24 = 1.4305135e-6f;
    float x0 = triangle[0];
    float y0 = triangle[1];
    float z0 = triangle[2];
    float x1 = triangle[3];
    float y1 = triangle[4];
    float z1 = triangle[5];
    float x2 = triangle[6];
    float y2 = triangle[7];
    float z2 = triangle[8];

    float area = orient2d(x0, y0, x1, y1, x2, y2);
    const float area_scale = fabsf((x1 - x0) * (y2 - y0))
        + fabsf((y1 - y0) * (x2 - x0));
    const float area_bound = gamma8 * area_scale;
    if (area == 0.0f) {
        const double area64 = ((double)x1 - (double)x0) * ((double)y2 - (double)y0)
            - ((double)y1 - (double)y0) * ((double)x2 - (double)x0);
        if (area64 != 0.0) {
            *reason |= UNCERTAIN_PROJECTED_AREA;
        } else if (on_degenerate_projection_v2(
            x0, y0, x1, y1, x2, y2, px, py, gamma8
        )) {
            *reason |= UNCERTAIN_PROJECTED_AREA;
        }
        return false;
    }
    if (fabsf(area) <= area_bound) {
        *reason |= UNCERTAIN_PROJECTED_AREA;
        return false;
    }

    *contribution = area > 0.0f ? (signed char)1 : (signed char)-1;
    if (area < 0.0f) {
        float temporary = x1;
        x1 = x2;
        x2 = temporary;
        temporary = y1;
        y1 = y2;
        y2 = temporary;
        temporary = z1;
        z1 = z2;
        z2 = temporary;
        area = -area;
    }

    const float e0 = orient2d(x0, y0, x1, y1, px, py);
    const float e1 = orient2d(x1, y1, x2, y2, px, py);
    const float e2 = orient2d(x2, y2, x0, y0, px, py);
    const float b0 = gamma8 * (
        fabsf((x1 - x0) * (py - y0)) + fabsf((y1 - y0) * (px - x0))
    );
    const float b1 = gamma8 * (
        fabsf((x2 - x1) * (py - y1)) + fabsf((y2 - y1) * (px - x1))
    );
    const float b2 = gamma8 * (
        fabsf((x0 - x2) * (py - y2)) + fabsf((y0 - y2) * (px - x2))
    );
    if (
        !edge_accept_refined_v2(e0, b0, x0, y0, x1, y1, px, py)
        || !edge_accept_refined_v2(e1, b1, x1, y1, x2, y2, px, py)
        || !edge_accept_refined_v2(e2, b2, x2, y2, x0, y0, px, py)
    ) {
        return false;
    }

    const float w0 = orient2d(px, py, x1, y1, x2, y2) / area;
    const float w1 = orient2d(px, py, x2, y2, x0, y0) / area;
    const float w2 = 1.0f - w0 - w1;
    *depth = w0 * z0 + w1 * z1 + w2 * z2;
    if (!isfinite(*depth)) {
        *reason |= UNCERTAIN_OUT_OF_RANGE;
        return false;
    }
    const float depth_scale = fmaxf(
        fabsf(w0 * z0) + fabsf(w1 * z1) + fabsf(w2 * z2) + fabsf(*depth),
        1.0f
    );
    const float area_margin = area - area_bound;
    if (area_margin <= 0.0f) {
        *reason |= UNCERTAIN_PROJECTED_AREA;
        return false;
    }
    const float condition_bound = area_bound / area_margin;
    *depth_error = (gamma24 + 4.0f * condition_bound) * depth_scale;
    const float nearest_center = floorf(*depth) + 0.5f;
    if (fabsf(*depth - nearest_center) <= *depth_error) {
        *reason |= UNCERTAIN_CROSSING_DEPTH;
        return false;
    }
    return true;
}

extern "C" __global__ void count_column_events_v2(
    const float* triangles,
    const int* sorted_tri_ids,
    const long long* tile_offsets,
    const int nx,
    const int* __restrict__ column_tile_ids,
    long long* hit_counts,
    unsigned int* uncertainty,
    const int column_count
) {
    long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (; tid < column_count; tid += stride) {
        const int x = (int)(tid % nx);
        const int y = (int)(tid / nx);
        const int tile_id = column_tile_ids[tid];
        const long long begin = tile_offsets[tile_id];
        const long long end = tile_offsets[tile_id + 1];
        const float px = (float)x + 0.5f;
        const float py = (float)y + 0.5f;
        long long count = 0;
        unsigned int reason = 0u;
        for (long long slot = begin; slot < end; ++slot) {
            const int triangle_id = sorted_tri_ids[slot];
            float depth = 0.0f;
            float error = 0.0f;
            signed char contribution = 0;
            if (evaluate_crossing_v2(
                &triangles[(long long)triangle_id * 9], px, py, &depth,
                &contribution, &reason, &error
            )) {
                ++count;
            }
        }
        hit_counts[tid] = count;
        uncertainty[tid] = reason;
    }
}

extern "C" __global__ void write_column_events_v2(
    const float* triangles,
    const int* sorted_tri_ids,
    const long long* tile_offsets,
    const int nx,
    const int* __restrict__ column_tile_ids,
    const long long* hit_offsets,
    float* depths,
    signed char* contributions,
    int* hit_columns,
    int* hit_triangle_ids,
    float* depth_errors,
    const int column_count
) {
    long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (; tid < column_count; tid += stride) {
        const int x = (int)(tid % nx);
        const int y = (int)(tid / nx);
        const int tile_id = column_tile_ids[tid];
        const long long begin = tile_offsets[tile_id];
        const long long end = tile_offsets[tile_id + 1];
        const float px = (float)x + 0.5f;
        const float py = (float)y + 0.5f;
        long long output = hit_offsets[tid];
        for (long long slot = begin; slot < end; ++slot) {
            const int triangle_id = sorted_tri_ids[slot];
            float depth = 0.0f;
            float error = 0.0f;
            signed char contribution = 0;
            unsigned int reason = 0u;
            if (evaluate_crossing_v2(
                &triangles[(long long)triangle_id * 9], px, py, &depth,
                &contribution, &reason, &error
            )) {
                depths[output] = depth;
                contributions[output] = contribution;
                hit_columns[output] = (int)tid;
                hit_triangle_ids[output] = triangle_id;
                depth_errors[output] = error;
                ++output;
            }
        }
    }
}

extern "C" __global__ void mark_column_event_uncertainty_v2(
    const long long* hit_offsets,
    const float* depths,
    const signed char* contributions,
    const float* depth_errors,
    unsigned int* uncertainty,
    const int column_count
) {
    long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (; tid < column_count; tid += stride) {
        const long long begin = hit_offsets[tid];
        const long long end = hit_offsets[tid + 1];
        int total_contribution = 0;
        unsigned int reason = uncertainty[tid];
        if (reason != 0u) {
            continue;
        }
        for (long long index = begin; index < end; ++index) {
            total_contribution += (int)contributions[index];
            if (index + 1 < end) {
                const float separation = depths[index + 1] - depths[index];
                if (separation == 0.0f) {
                    reason |= UNCERTAIN_COINCIDENT_CROSSING;
                } else if (separation <= depth_errors[index] + depth_errors[index + 1]) {
                    reason |= UNCERTAIN_CROSSING_ORDER;
                }
            }
        }
        if (total_contribution != 0) {
            reason |= UNCERTAIN_WINDING_STATE;
        }
        uncertainty[tid] = reason;
    }
}

extern "C" __global__ void fill_dense_v2(
    const float* depths,
    const signed char* contributions,
    const long long* hit_offsets,
    const unsigned int* uncertainty,
    const int nx,
    const int ny,
    const int nz,
    unsigned long long* dense_words,
    const int column_count
) {
    long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (; tid < column_count; tid += stride) {
        if (uncertainty[tid] != 0u) {
            continue;
        }
        const int x = (int)(tid % nx);
        const int y = (int)(tid / nx);
        const long long end = hit_offsets[tid + 1];
        long long cursor = hit_offsets[tid];
        int winding = 0;
        for (int z = 0; z < nz; ++z) {
            const float center = (float)z + 0.5f;
            bool boundary = false;
            while (cursor < end && depths[cursor] <= center) {
                const float depth = depths[cursor];
                int delta = 0;
                while (cursor < end && depths[cursor] == depth) {
                    delta += (int)contributions[cursor];
                    ++cursor;
                }
                if (depth == center) {
                    boundary = true;
                }
                winding += delta;
            }
            if (boundary || winding != 0) {
                const long long linear = x + (long long)nx * (y + (long long)ny * z);
                atomicOr(&dense_words[linear >> 6], 1ULL << (linear & 63));
            }
        }
    }
}

extern "C" __global__ void mark_active_bricks_v2(
    const float* depths,
    const signed char* contributions,
    const long long* hit_offsets,
    const unsigned int* uncertainty,
    const int nx,
    const int ny,
    const int nz,
    const int brick_size,
    const int brick_nx,
    const int brick_ny,
    unsigned long long* active_brick_words,
    const int column_count
) {
    long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (; tid < column_count; tid += stride) {
        if (uncertainty[tid] != 0u) {
            continue;
        }
        const int x = (int)(tid % nx);
        const int y = (int)(tid / nx);
        const int bx = x / brick_size;
        const int by = y / brick_size;
        const long long end = hit_offsets[tid + 1];
        long long cursor = hit_offsets[tid];
        int winding = 0;
        for (int z = 0; z < nz; ++z) {
            const float center = (float)z + 0.5f;
            bool boundary = false;
            while (cursor < end && depths[cursor] <= center) {
                const float depth = depths[cursor];
                int delta = 0;
                while (cursor < end && depths[cursor] == depth) {
                    delta += (int)contributions[cursor];
                    ++cursor;
                }
                if (depth == center) {
                    boundary = true;
                }
                winding += delta;
            }
            if (boundary || winding != 0) {
                const int bz = z / brick_size;
                const long long brick_linear = bx + (long long)brick_nx * (
                    by + (long long)brick_ny * bz
                );
                atomicOr(
                    &active_brick_words[brick_linear >> 6],
                    1ULL << (brick_linear & 63)
                );
            }
        }
    }
}

extern "C" __global__ void fill_sparse_bricks_v2(
    const float* depths,
    const signed char* contributions,
    const long long* hit_offsets,
    const unsigned int* uncertainty,
    const int nx,
    const int ny,
    const int nz,
    const int brick_size,
    const int brick_nx,
    const int brick_ny,
    const int* brick_index_map,
    unsigned long long* brick_words,
    const int column_count
) {
    long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (; tid < column_count; tid += stride) {
        if (uncertainty[tid] != 0u) {
            continue;
        }
        const int x = (int)(tid % nx);
        const int y = (int)(tid / nx);
        const int bx = x / brick_size;
        const int by = y / brick_size;
        const int local_x = x & (brick_size - 1);
        const int local_y = y & (brick_size - 1);
        const long long end = hit_offsets[tid + 1];
        long long cursor = hit_offsets[tid];
        int winding = 0;
        for (int z = 0; z < nz; ++z) {
            const float center = (float)z + 0.5f;
            bool boundary = false;
            while (cursor < end && depths[cursor] <= center) {
                const float depth = depths[cursor];
                int delta = 0;
                while (cursor < end && depths[cursor] == depth) {
                    delta += (int)contributions[cursor];
                    ++cursor;
                }
                if (depth == center) {
                    boundary = true;
                }
                winding += delta;
            }
            if (boundary || winding != 0) {
                const int bz = z / brick_size;
                const long long brick_linear = bx + (long long)brick_nx * (
                    by + (long long)brick_ny * bz
                );
                const int brick_index = brick_index_map[brick_linear];
                if (brick_index >= 0) {
                    const int local_z = z & (brick_size - 1);
                    const int bit = local_x + brick_size * (
                        local_y + brick_size * local_z
                    );
                    atomicOr(
                        &brick_words[(long long)brick_index * 8 + (bit >> 6)],
                        1ULL << (bit & 63)
                    );
                }
            }
        }
    }
}

extern "C" __global__ void fill_dense_overrides_v2(
    const int* columns,
    const long long* interval_offsets,
    const int* interval_starts,
    const int* interval_ends,
    const int nx,
    const int ny,
    unsigned long long* dense_words,
    const int override_count
) {
    long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    const long long slice_size = (long long)nx * ny;
    for (; tid < override_count; tid += stride) {
        const int column = columns[tid];
        const long long begin = interval_offsets[tid];
        const long long end = interval_offsets[tid + 1];
        for (long long interval = begin; interval < end; ++interval) {
            for (int z = interval_starts[interval]; z <= interval_ends[interval]; ++z) {
                const long long linear = column + slice_size * z;
                atomicOr(&dense_words[linear >> 6], 1ULL << (linear & 63));
            }
        }
    }
}

extern "C" __global__ void mark_override_bricks_v2(
    const int* columns,
    const long long* interval_offsets,
    const int* interval_starts,
    const int* interval_ends,
    const int nx,
    const int brick_size,
    const int brick_nx,
    const int brick_ny,
    unsigned long long* active_brick_words,
    const int override_count
) {
    long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (; tid < override_count; tid += stride) {
        const int column = columns[tid];
        const int x = column % nx;
        const int y = column / nx;
        const int bx = x / brick_size;
        const int by = y / brick_size;
        const long long begin = interval_offsets[tid];
        const long long end = interval_offsets[tid + 1];
        for (long long interval = begin; interval < end; ++interval) {
            const int z_begin = interval_starts[interval];
            const int z_end = interval_ends[interval];
            if (z_begin > z_end) {
                continue;
            }
            const int brick_z_begin = z_begin / brick_size;
            const int brick_z_end = z_end / brick_size;
            for (int bz = brick_z_begin; bz <= brick_z_end; ++bz) {
                const long long brick_linear = bx + (long long)brick_nx * (
                    by + (long long)brick_ny * bz
                );
                atomicOr(
                    &active_brick_words[brick_linear >> 6],
                    1ULL << (brick_linear & 63)
                );
            }
        }
    }
}

extern "C" __global__ void fill_sparse_overrides_v2(
    const int* columns,
    const long long* interval_offsets,
    const int* interval_starts,
    const int* interval_ends,
    const int nx,
    const int brick_size,
    const int brick_nx,
    const int brick_ny,
    const int* brick_index_map,
    unsigned long long* brick_words,
    const int override_count
) {
    long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (; tid < override_count; tid += stride) {
        const int column = columns[tid];
        const int x = column % nx;
        const int y = column / nx;
        const int bx = x / brick_size;
        const int by = y / brick_size;
        const int local_x = x & (brick_size - 1);
        const int local_y = y & (brick_size - 1);
        const long long begin = interval_offsets[tid];
        const long long end = interval_offsets[tid + 1];
        for (long long interval = begin; interval < end; ++interval) {
            for (int z = interval_starts[interval]; z <= interval_ends[interval]; ++z) {
                const int bz = z / brick_size;
                const long long brick_linear = bx + (long long)brick_nx * (
                    by + (long long)brick_ny * bz
                );
                const int brick_index = brick_index_map[brick_linear];
                if (brick_index >= 0) {
                    const int local_z = z & (brick_size - 1);
                    const int bit = local_x + brick_size * (
                        local_y + brick_size * local_z
                    );
                    atomicOr(
                        &brick_words[(long long)brick_index * 8 + (bit >> 6)],
                        1ULL << (bit & 63)
                    );
                }
            }
        }
    }
}
"""
