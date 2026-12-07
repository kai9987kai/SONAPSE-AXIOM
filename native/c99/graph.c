/* Native INT8 threshold graph evaluator for a checked, bounded DAG. */
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define AX_PUBLIC __declspec(dllexport)
#else
#define AX_PUBLIC
#endif

/* Each gate has two input slots, two signed weights, and one signed bias.
   A negative input index denotes an unused slot. */
AX_PUBLIC int axiom_execute_graph(size_t input_count, size_t gate_count, size_t output_count,
                                  size_t batch, const int32_t *gates, const int32_t *outputs,
                                  const uint8_t *input, uint8_t *output, uint8_t *state) {
    if (input_count < 1 || input_count > 256 || gate_count > 8192 || output_count < 1
        || output_count > 256 || batch < 1 || batch > 65536) return -1;
    for (size_t j = 0; j < gate_count; ++j) {
        const int32_t *gate = gates + 5 * j;
        if (gate[0] < -1 || gate[1] < -1 || gate[0] >= (int32_t)(input_count + j)
            || gate[1] >= (int32_t)(input_count + j)) return -1;
        if (gate[2] < -128 || gate[2] > 127 || gate[3] < -128 || gate[3] > 127
            || gate[4] < -128 || gate[4] > 127) return -1;
    }
    for (size_t j = 0; j < output_count; ++j) {
        if (outputs[j] < 0 || (size_t)outputs[j] >= input_count + gate_count) return -1;
    }
    for (size_t row = 0; row < batch; ++row) {
        for (size_t j = 0; j < input_count; ++j) {
            const uint8_t bit = input[input_count * row + j];
            if (bit > 1) return -1;
            state[j] = bit;
        }
        for (size_t j = 0; j < gate_count; ++j) {
            const int32_t *gate = gates + 5 * j;
            int32_t value = gate[4];
            if (gate[0] >= 0) value += gate[2] * state[gate[0]];
            if (gate[1] >= 0) value += gate[3] * state[gate[1]];
            state[input_count + j] = value > 0 ? 1 : 0;
        }
        for (size_t j = 0; j < output_count; ++j) output[output_count * row + j] = state[outputs[j]];
    }
    return 0;
}

AX_PUBLIC int axiom_reference_batch(size_t batch, size_t steps, const int32_t *ops,
                                    const int32_t *words, int32_t *output) {
    if (batch < 1 || batch > 65536 || steps < 1 || steps > 8) return -1;
    for (size_t col = 0; col < steps; ++col) {
        if (ops[col] < 0 || ops[col] > 3) return -1;
    }
    for (size_t row = 0; row < batch; ++row) {
        const int32_t *values = words + (steps + 1) * row;
        int32_t value = values[0];
        if (value < 0 || value > 7) return -1;
        for (size_t col = 0; col < steps; ++col) {
            const int32_t rhs = values[col+1];
            if (rhs < 0 || rhs > 7) return -1;
            switch (ops[col]) {
            case 0: value = (value + rhs) & 7; break;
            case 1: value ^= rhs; break;
            case 2: if (rhs < value) value = rhs; break;
            case 3: if (rhs > value) value = rhs; break;
            }
        }
        output[row] = value;
    }
    return 0;
}
