#include <stddef.h>
#include <stdint.h>
#include <time.h>

uint64_t solve(const double (*restrict cache)[2], const uint64_t *restrict rows,
           size_t n, size_t width, double *restrict out) {
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (size_t j = 0; j < n; ++j) {
        double a = 0, b = 0;
        for (size_t i = 0; i < width; ++i) {
            uint64_t r = rows[j * width + i];
            a += cache[r][0];
            b += cache[r][1];
        }
        out[j] = a / b;
    }
    clock_gettime(CLOCK_MONOTONIC, &end);
    return (end.tv_sec - start.tv_sec) * 1000000000LL + end.tv_nsec - start.tv_nsec;
}
